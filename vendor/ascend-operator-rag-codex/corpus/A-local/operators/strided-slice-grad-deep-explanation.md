# 第九题 StridedSliceGrad 精讲：从公式到四缓冲向量流水线

> 讲解对象：`StridedSliceGrad_1319203_fourbuf_AB_20261115.zip`（提交号 1319203，包名里的 fourbuf 指 kernel 的四槽向量流水线，AB 是作者的 A/B 实验构建标记）。
> 开发版本：**CANN 9.1.0**（按你的要求固定为基线；包内 README 写的是「加载 CANN 9.0.0 或 9.1.0 环境」，def 里 `AddConfig("ascend910b")`，build.sh 默认目标也是 910B 系列。最终以你在 910B + 9.1.0 上 `bash build.sh` 能编过为准——本机无 CANN，本文所有结论来自读代码 + CPU 实验，没有一条是真机编译/计时结果。）
> 读法：先读第 1 章把公式算通，后面每一层代码都只是「把公式搬进硬件」的不同办法。

---

## 第 0 章 全景：这个算子在算什么、难在哪

StridedSliceGrad 是 TensorFlow `strided_slice` 的反向算子。前向从张量 $x$ 里按 (begin, end, strides) 抽出一个「带步长的子张量」；反向拿到这份子张量的梯度 $dy$，要把它**散射回** $x$ 的形状里，没被抽中的位置全部补 0：

- 输入：`shape`（原张量形状）、`begin`、`end`、`strides`（四个整数张量）、`dy`（上游梯度）；
- 属性：`begin_mask`、`end_mask`、`ellipsis_mask`、`new_axis_mask`、`shrink_axis_mask` 五个掩码；
- 输出：`y`，形状 = `shape` 给出的形状，dtype 与 `dy` 相同。

它难的地方不在算术——**全程没有一次浮点运算**，只有「清零 + 拷贝」。难在三件事：

1. **参数空间巨大**：四个索引张量各自可以是 int32 或 int64（官方用例逐输入独立随机），`dy` 支持 14 种 dtype，五个掩码任意组合，还有负步长、负下标、shrink 降维、ellipsis 展开……朴素地按组合编译 kernel 会直接编译超时（def 文件头算过这笔账：$2^4 \times 14 = 224$ 列）。
2. **host 侧读不到参数值**：在平台的 aclnn 单算子路径下，tiling/infershape 阶段拿到的输入张量数据不可靠（包里注释记录了实测的空指针、非法指针、垃圾内容三种翻车方式）。所以切片计划必须搬到 **kernel 内部在设备侧现算**——这是理解本包一切设计的主线。
3. **性能形状极端**：判题的形状很小（样例输出只有 240 个元素），总耗时是 µs 级，固定开销（启动、读参数、同步）占大头；而散射的「连续段」长度随步长变化剧烈：步长 1 时是长段，步长 2 时碎成单点。kernel 为此准备了**七八条不同的搬运路径**，按形状现场分流。

包的整体分工：

| 文件 | 职责 |
| --- | --- |
| `op_host/strided_slice_grad_def.cpp` | 声明 5 输入 1 输出 5 属性；用 `DataTypeForBinQuery` 把 224 种组合收敛成 1 份二进制 |
| `op_host/strided_slice_grad_infershape.cpp` | **故意不读任何张量值**：输出 shape 沿用调用方给的，只推导 dtype |
| `op_host/strided_slice_grad_tiling.cpp` | 只用 shape/attr/dtype 做静态规划：分核粒度 grain、blockFactor、ubFactor、寻址模式 key |
| `op_kernel/strided_slice_grad_tiling_data.h` | 26 个字段的 TilingData（形状、掩码、unit、indexIs64[3] 等） |
| `op_kernel/strided_slice_grad.h` | 1009 行 kernel：设备侧建计划（BuildPlan）→ 运行游标（RunCursor）→ 七条搬运路径分流 |
| `samples/reference.py` | TF golden + 一个 numpy 兜底实现（TF 不接受的两类构造走兜底） |

---

## 第 1 章 公式：先把「抽」和「散」算清楚

### 1.1 前向 StridedSlice 在一维上做什么

先只看一维。原轴长度 $n$，参数 $(b, e, s)$（begin、end、strides，$s \neq 0$）。前向选出的下标集合是一个等差数列：

$$I(b, e, s) = \{\, b + ks \;\mid\; k = 0, 1, 2, \dots,\ \text{直到越过 } e \,\}$$

选出的个数（也就是 $dy$ 在这一维的长度）为：

$$m = \left\lceil \frac{e - b}{s} \right\rceil \quad (s > 0), \qquad m = \left\lceil \frac{b - e}{-s} \right\rceil \quad (s < 0)$$

（两种写法可以统一成 $m = \max\left(0,\ \left\lceil \dfrac{e-b}{s} \right\rceil\right)$，因为 $s<0$ 时分子分母同号取整自动成立。）

在用公式之前，参数要先做 **TF 规范化**（canonicalization），三步：

1. **掩码覆盖**：若 `begin_mask` 的第 $i$ 位为 1，则 $b_i$ 被忽略，正步长时取 $0$、负步长时取 $n_i - 1$；`end_mask` 同理（正步长取 $n_i$、负步长取 $-1$）。
2. **负下标回绕**：$b < 0 \Rightarrow b \mathrel{+}= n$；$e < 0 \Rightarrow e \mathrel{+}= n$。
3. **按方向截断**：$s > 0$ 时 $b, e$ 截断到 $[0, n]$；$s < 0$ 时截断到 $[-1, n-1]$（$-1$ 是「一直走到下标 0」的哨兵值）。

### 1.2 反向：一个散射公式

前向是 gather（抽），反向就是它的转置——scatter（散）：先把 $y$ 全部清零，再把 $dy$ 的每个元素放回它当初被抽走的位置。多维时每一维独立地选下标，位置由各维下标组合决定：

$$y[j_0, j_1, \dots, j_{r-1}] = \begin{cases} dy[k_0, k_1, \dots] & \text{若每个 } j_i \text{ 都是第 } i \text{ 维选中的第 } k_i \text{ 个下标} \\ 0 & \text{否则} \end{cases}$$

注意两个推论，它们决定了整个 kernel 的形态：

- **不需要加法**。前向抽取是下标的单射（同一个位置不会被抽两次），所以散射时每个输出位置至多被写一次——纯拷贝，不用 atomic、不用累加。这与 PadV3Grad 那种「多对一折叠求和」形成鲜明对比。
- **不需要看数据的值**。$y$ 的每个元素要么是 0，要么是某个 $dy$ 元素的逐字节复制。所以 kernel 完全可以对 dtype 无感：把数据按「字」（1/2/4 字节）搬运即可。这一点是第 2 章 def 收敛和第 4 章模板设计的根。

### 1.3 五个掩码各自改什么

| 掩码 | 作用 | 对计划的影响 |
| --- | --- | --- |
| `begin_mask` / `end_mask` | 第 $i$ 位为 1 时忽略 $b_i$ / $e_i$，取该方向的整段 | $b_i$ 不必读（或读了不用） |
| `ellipsis_mask` | 某一位代表「省略号」：展开成若干个整轴（$b=0$、$s=1$、取满） | 展开的轴数 = $r - \text{实际给出的轴数}$ |
| `new_axis_mask` | 第 $i$ 位为 1 时在 $dy$ 里多出一维长度 1，**不对应** $y$ 的任何轴 | 只推进 $dy$ 的轴号，不占输出轴 |
| `shrink_axis_mask` | 第 $i$ 维被「抽掉」：只取下标 $b_i$ 这一个位置，$dy$ 里没有这一维 | 该轴在 $y$ 中位置固定为 $b_i$，不消耗 $dy$ 轴 |

### 1.4 手算例（实验 E-1，真实跑过）

形状 $[3, 4]$，begin $[0, 1]$，end $[3, 4]$，strides $[1, 2]$，无掩码。

- 第 0 维：$I = \{0, 1, 2\}$，$m_0 = \lceil (3-0)/1 \rceil = 3$；
- 第 1 维：$I = \{1, 3\}$（$1, 1+2=3$，再加 2 是 5 越过 $e=4$），$m_1 = \lceil (4-1)/2 \rceil = 2$。

所以 $dy$ 形状 $[3, 2]$。取 $dy = \begin{pmatrix} 10 & 11 \\ 20 & 21 \\ 30 & 31 \end{pmatrix}$，散射结果：

$$y = \begin{pmatrix} 0 & 10 & 0 & 11 \\ 0 & 20 & 0 & 21 \\ 0 & 30 & 0 & 31 \end{pmatrix}$$

$dy$ 只落在第 1、3 列，其余全 0——实验 E-1 用包里的参考实现跑出的正是这个矩阵。

shrink 的例子（E-1b）：形状 $[3,4]$，`shrink_axis_mask = 0b01`，begin $[2, 0]$。第 0 维被 shrink：只取行 2，$dy$ 降为一维 $[7, 8, 9, 10]$，结果只有第 2 行非零。

### 1.5 样例用例（case.json）

$x$ 形状 $[2, 4, 5, 6]$，begin $[0, 1, 0, 0]$，end $[2, 4, 5, 6]$，strides 全 1，无掩码。逐维个数：$2, 3, 5, 6$，所以 $dy$ 是 $[2, 3, 5, 6]$（180 个元素），$y$ 是 $[2, 4, 5, 6]$（240 个）。被跳过的只有第 1 维的第 0 行：$y$ 里下标 $[*, 0, *, *]$ 的 60 个元素为 0，其余是 $dy$ 的原样搬运。这个用例后面还会反复出现：它的散射结构是「两段长 90 的连续拷贝 + 两段长 30 的零」（第 4.3 节游标折叠会算出这个结论）。

---

## 第 2 章 host 三件套：少读、少算、只做静态规划

### 2.1 def：224 种组合怎么收敛成 1 份二进制

def 声明了 14 种 $dy$ dtype（bf16、fp16、float、int64/32/16/8 及其无符号版、double、complex32/64）和四个索引输入各自的 {int32, int64}。关键手法是 `DataTypeForBinQuery`：

- 四个索引输入无论实际是 int32 还是 int64，二进制查询都映射到 INT32；
- 14 种 $dy$ 全部映射到 FLOAT 的二进制。

于是框架实际只需要编译**一份** kernel 二进制。代价是：二进制本身不知道真实 dtype——真实信息改由 tiling 在运行时传给 kernel：索引的位宽放在 `indexIs64[3]`（begin/end/strides 各一份）里，数据的字宽放在 `unit` 里（见 3.2）。这正是「二进制与 dtype 解耦」的完整闭环。

五个掩码属性都是 OPTIONAL、默认 0。`AddConfig("ascend910b")` 固定目标平台。

### 2.2 infershape：故意什么都不读

`InferShapeStridedSliceGrad` 只检查输出 shape 指针非空就返回成功——**不推导、不改写**输出形状（注释说得很直白：调用方 aclnn 已经按用例给出了正确形状）；`InferDataType` 把输出 dtype 设成输入 4 号（$dy$）的 dtype，仅此而已。

为什么这么「消极」？因为输出形状取决于 `shape` 张量的**值**，而这个阶段取值不可靠（2.3 节 tiling 注释记录了三种实测翻车）。与其冒险读，不如不读：形状由调用方负责，取值的事全部下沉到 kernel。这与 PadV3Grad 最后的修法（host 完全不依赖输入数据）是同一条经验，只是这里从一开始就这么设计。

### 2.3 tiling：只碰 shape / attr / dtype

tiling 函数读的全是元信息：输出与 $dy$ 的 shape、五个 attr、四个索引输入的 desc（只要位宽）。它算出：

- `totalNum`、`dyNum`：输出与 $dy$ 的元素总数（带 int64 溢出检查）；
- `rank`、`dyRank`、`dims[8]`、`dyDims[8]`：两组形状；
- `vectorLen`：begin 的长度（截断到 32）；
- `masks[5]`、`indexIs64[3]`：原样转交 kernel；
- `unit` 与 tilingKey：按 $dy$ 的字节宽决定（3.2 节）；
- `blockFactor`、`ubFactor` 与 blockDim：分核方案（第 3 章专讲）；
- workspace 固定 0。

注意它**没有**读 ubSize 来算 ubFactor——`ubFactor` 用写死的 $16384 / \text{elementBytes}$ 上限（见 3.3），这是个有意的保守选择还是疏漏，代码里没有说明；实际效果是 tile 不超过 16KB 数据量，远小于 192KB 的 UB，UB 里还要放输入/输出/索引等多个缓冲，这个上限并不离谱。

---

## 第 3 章 tiling 算术：grain、整行启发式与三种字宽

### 3.1 grain：先定「一粒」有多大

分核的第一步是选粒度 `grain`（单位：元素）：

$$grain = \begin{cases} 1024 / B & dyNum = 0 \ \text{或}\ dyNum < totalNum/4 \ \text{或}\ rank = 1 \\ 128 / B & \text{一般情况且 } B = 1 \\ 256 / B & \text{一般情况且 } B \ge 2 \end{cases}$$

其中 $B$ 是元素字节数。设计直觉：输出里零占绝大多数时（$dyNum < totalNum/4$，散射很稀疏），活儿主要是「写零」，粒度放大到 1024 字节量级减少分核开销；一维同理；稠密时粒度小一些（128/256 字节）让更多核有活干。

### 3.2 字宽模式：unit 与三种 Word

kernel 模板参数只有寻址字宽一条轴（`strided_slice_grad.cpp` 的分发）：

| $dy$ 字节宽 | tilingKey | Word 类型 | unit（每元素几个 Word） |
| --- | --- | --- | --- |
| 1（int8/uint8） | MODE_0 | `uint8_t` | 1 |
| 2（fp16/bf16/int16/uint16） | MODE_2 | `uint16_t` | 1 |
| 4（float/int32/uint32/complex32） | MODE_1 | `uint32_t` | 1 |
| 8（double/int64/uint64/complex64） | MODE_1 | `uint32_t` | 2 |

8 字节类型复用 4 字节字、每元素搬 2 个字——所以总共只需 3 份模板实例。`tiling_key.h` 的文件头注释说「共 2 种」，与代码实际的 3 种对不上（MODE_2 是后来给 2 字节类型单加的），属于注释滞后，不影响功能，读代码时以 `.cpp` 的分发为准。

### 3.3 整行启发式与 blockFactor / ubFactor

一般情形之后还有一条**整行调整**：若掩码里没有 ellipsis/new_axis/shrink、$rank = dyRank > 1$、且 $totalNum \le 4096/B$（小输出），就从最后一维往前找「$dy$ 与 $y$ 等长」的连续后缀轴，把 grain 改成「一个完整外层行的长度」，条件是它落在 $[grain, 2 \cdot grain]$ 内且字节数 32 对齐。目的：让一整行（连同它的零段）落在同一个核里，避免一行被两个核劈开、各自再付一遍固定开销。

然后：

$$grains = \left\lceil \frac{totalNum}{grain} \right\rceil, \quad perCore = \left\lceil \frac{grains}{cores} \right\rceil, \quad blockFactor = perCore \times grain$$

$$ubFactor = \min\left(\frac{16384}{B},\ blockFactor\right), \qquad blocks = \left\lceil \frac{grains}{perCore} \right\rceil$$

每个核负责输出线性地址上连续的 $[pos, last)$ 一段，长度 $blockFactor$（尾核截断）。

### 3.4 样例的 tiling（实验 E-3，真实跑过）

样例：$y$ $[2,4,5,6]$ fp32，$cores = 64$（UT 的配置）。

- $totalNum = 240$，$dyNum = 180$；$180 \ge 240/4 = 60$ 且 $rank = 4$，走一般情形：$grain = 256/4 = 64$；
- 整行调整：后缀等长轴是第 3 维（6）和第 2 维（5），到第 1 维 $4 \neq 3$ 停；$row = 6 \times 5 \times 4 = 120$；$120 \in [64, 128]$ 且 $120 \times 4 = 480$ 是 32 的倍数 → $grain = 120$；
- $grains = 2$，$perCore = 1$，$blockFactor = 120$，$ubFactor = \min(4096, 120) = 120$，$blocks = 2$。

结果：**2 个核，每核恰好一整行**（120 个输出 = 90 个拷贝 + 30 个零）。这正是整行启发式想要的效果。

> ⚠️ 顺带一条实测结论：包里 host UT 的期望 tiling 数据字符串还停在模板占位值 `"0 1 0 "`，文件头 TODO 也承认「期望值基于初始模板实现，修改 tiling 逻辑后请更新」。按当前 tiling 代码推算，样例的真实结果应是上面这组数（key = 1 恰好对得上，数据串对不上）。在真机跑 `build.sh -u` 时这条 UT 大概率会红——不是 tiling 错了，是期望值没跟着改。

---

## 第 4 章 kernel：设备侧建计划 + 游标 + 七条搬运路径

kernel 主类 `StridedSliceGrad<Word>`（`op_kernel/strided_slice_grad.h`，1009 行）。`Init` 只做三件事：记下 `unit_`、把 begin/strides 的 GM 地址存成裸指针、给 $dy$/$y$ 建 GlobalTensor（长度按 Word 计）。注意 `shape` 和 `end` 两个 GM 地址在 Init 的参数表里**直接被匿名参数吞掉了**——kernel 根本不读它们（4.1 会解释为什么合法）。

### 4.1 BuildPlan：计划在设备侧现算，而且不读 end

`SlicePlan` 是每输出轴三个数：`start`（该轴第一个被选中下标，已规范化）、`stride`（原步长）、`dyAxis`（对应 $dy$ 的哪一轴，shrink 轴为 -1）。

为什么不需要 `end`？因为每一维选多少个，**由 $dy$ 的形状直接给出**（`dyDims` 是 host 从 $dy$ 的真实 shape 抄来的，必然与 end/mask 的效果一致）。计划只需要回答两个问题：第一个元素在哪（begin + 规范化）、相邻元素隔多远（stride）。`end` 与 `end_mask` 因此全程无人使用——tiling 把五个掩码都传了进来，kernel 只消费 begin/ellipsis/new_axis/shrink 四个。这不是遗漏，是「计数从 dy 来」契约的自然结果（BuildPlan 上方的注释写明了这一点）。

两条建计划路径：

- **BuildRegularPlan（快路径）**：无 ellipsis/new_axis/shrink 且 $rank = dyRank$ 时走它。把 begin、strides 用两次 `DataCopyPad` 搬进 UB 的 `idxBuf_`（每槽 $8 \times 8 = 64$ 字节，只搬实际用到的轴数），一道 `MTE2_S` 栅栏等 DMA 落地，然后标量逐轴读值、调 `SetSliceAxis` 规范化。
- **BuildPlan（全路径）**：先数 ellipsis 的个数与实际消耗的轴数，算出 ellipsis 要展开几轴；按掩码逐项推进：ellipsis 处插入若干恒等轴，new_axis 处只推进 $dy$ 轴号，shrink 处把 $b_i$ 规范化（负数回绕、截断到 $[0, n-1]$）后记为固定位置。begin/strides 只在「真的会被用到」时才 DMA（`readBegin`/`readStride` 的位运算判据），掩码全覆盖的轴连搬都不搬。

`SetSliceAxis` 的规范化与 1.1 节公式一一对应：步长为 0 时兜底成 1 并截断到 $\pm 2^{40}$；被 begin_mask 覆盖时起点取 $0$（正步长）或 $n-1$（负步长）；负起点回绕；最后按方向截断（正步长 $[0, n]$，负步长 $[-1, n-1]$）。

### 4.2 RunCursor：把多维散射折叠成一串「连续段」

计划建好后，散射被重新表述为：**输出线性地址上的一串连续段（run）**，每段对应 $dy$ 里的一串连续元素。`RunCursor` 负责按输出地址递增的顺序枚举这些段。

折叠规则（从最内轴向外）：维护一个当前段长 `length` 和一个「还能继续折叠」标志。某轴若步长为 1 或个数为 1，它的贡献可以乘进 `length`；且只有当它**取满整轴**（个数 = 该轴长度）时，外层才允许继续折叠——否则段与段之间会出现空洞，折叠必须停，这轴变成游标的一个「进位轴」（Axis：count、dstStep、srcStep）。负步长轴在 Init 时就把起点折算到最低端（`low += (count-1) * step`），并把 $dy$ 侧的基址同步偏移，于是枚举时输出地址永远递增、只有输入侧可能倒着走。

样例的折叠（实验 E-4，真实跑过）：轴 3（6 个、取满）× 轴 2（5 个、取满）折进段长得 30；轴 1 是 3 个但整轴长 4，没取满——但它步长为 1 仍可乘进段长（段内连续），段长变 90，折叠到此为止；轴 0（2 个）成为唯一的进位轴，dstStep = 120、srcStep = 90。最终：**两段，长 90，dst = 30 与 150，src = 0 与 90**——与 1.5 节的手算完全一致。

反例：把样例最后一维改成步长 2（选 $\{0, 2, 4\}$），段长立刻塌成 1，共 60 个单点段（E-4 第二组输出）。这就是为什么步长 2 必须有专门的向量路径（4.6）：走通用游标的话，每段只有 1 个元素，DMA 条数爆炸。

游标还有两个精细件：

- **按核定位**：每个核只负责 $[pos, last)$，Init 时用「自顶向下逐轴整除」一步算出第一个与本核相交的段（包括段被核边界劈开的情况），不用从头枚举。
- **AdvanceGroup / InnerLeft 等**：供批量路径一次跳过整组段。

### 4.3 Process 的分流树

`Process()` 是整棵决策树，顺序即优先级：

1. 本核区间为空 → 返回；
2. $dyNum = 0$（前向抽了个空集）→ `StreamRuns` 全程写零；
3. $totalNum = dyNum = 1$ → 单元素直通（一 DMA 读、一 DMA 写）；
4. 建计划；
5. **向量快路径**（仅 Word 为 2/4 字节且 $unit = 1$）：尾轴步长 2 → `ExpandStrideTwo` 或四槽版；尾轴步长 −1 且 $dyNum = totalNum$（整张量反转）→ `ReverseDense` 或四槽版；尾轴步长 4/8 → `ExpandSparsePowerOfTwo`。准入还要满足对齐条件（$pos$、$tile$ 是步长的倍数等）与 `CanExpand`/`CanReverse` 的全图形状核验；
6. 通用路径：游标定位后，若本核区间总长 $\le$ 1024 字节且能装进一个 tile → `TrySmallRuns`（4.5）；若第一段就是全图恒等拷贝 → `CopyDense`（4.4）；段长 $\ge 8$ → `StreamRuns`（4.4）；否则 → `PackTiles`（4.5）。

### 4.4 两条「流式」路径：CopyDense 与 StreamRuns

**CopyDense**（整段恒等拷贝）：输入、输出各一个槽还不够，它把**平时用来放零的 outputBuf 当第二个输入槽**，两个槽交替：一槽在被 MTE3 写出时，另一槽可以被 MTE2 填入。事件标志按槽号配对（`MTE2_MTE3` / `MTE3_MTE2` 各两套），这是全包最朴素的一处双缓冲。

**StreamRuns**（通用流式）：按游标顺序走本核区间：落在段外（空洞）就写零——零来自一块**只清一次、反复复用**的零 tile（`EnsureZeroTile`）；落在段内就 `Load → Fence → Store → Fence` 直通。段内的批量优化 `StreamBatch`：当一串等间距的完整段恰好「输入侧连续、输出侧等距」时，用一条 `blockCount = batch` 的多块 DMA 一次搬完所有段，再用一条多块 DMA 把预先备好的零 tile 盖住段间空隙——把 $O(\text{段数})$ 条 DMA 压成 2 条（batch 上限 32）。

### 4.5 两条「攒 tile」路径：PackTiles 与 TrySmallRuns / TryBucketedSpans

**PackTiles**（短段/反向段）：输出 tile 先整块清零，然后把落进这个 tile 的所有段**逐字标量散射**进去，最后一次写回。$dy$ 侧用一个「页缓存」：`EnsurePage` 按 $tile$ 对齐把 $dy$ 一页页 DMA 进 UB（页内随机读靠标量 `GetValue`），避免对 GM 做细粒度访问。整 tile 共享一次 GM 写——段越碎，这条路相对 StreamRuns 越划算。`PackGroup` 是它对「单点段成组」的加速：组内只递增局部偏移，连反向都只是一个减法。

**TrySmallRuns**（小区间专用）：当本核区间 $\le$ 1024 字节时，争取**一条 DMA 读 + 一条 DMA 写**搞定。手法是 `DataCopyPad` 的硬件填充：搬运时把目标在 32B 块内的左右未对齐部分用 pad（值 0）补齐，于是「段 + 它在块内的零边」一次搬完；块与块之间的零再用标量 `Duplicate` 补（`ClearOutputBytes`）。若区间里有多个等距的段（$\le 8$ 个），还能用一条多块 DMA（`blockCount = count`，块距 = 段距）一次全搬。装不下就退回 **TryBucketedSpans**：逐段用带 pad 的 DMA 放进同一块输出 tile 的对应位置（最多 8 段、段间 32B 块不许重叠），空隙清零，最后仍是一条写回。

### 4.6 向量快路径：Gather 展开与掩码清零

步长 2/4/8 的尾轴在通用路径里段长为 1，但这类散射有个结构：输出位置是等距的。`ExpandStrideTwo` 的做法是**反过来用 Gather**：先把 $dy$ 连续读入 UB，再用一张下标表把每个元素「撒」到输出 tile 的偶数/奇数位置上：

- 下标表只建一次：`CreateVecIndex` 生成 $0, 1, 2, \dots$，`ShiftRight` 除以 2 得到源下标，`ShiftLeft` 乘上字宽得到字节偏移；
- `Gather(out, input, offsets, ...)` 按表把源字搬到目标位置——被 Gather 选中的位置写好，没被选中的位置（空洞）里是旧数据；
- `ClearVectorHoles` 用带掩码的 `Duplicate` 把空洞位置清零：步长 2 的掩码是交替位模式 $0x5555\dots$ 或 $0xAAAA\dots$（取决于起点 $first$ 是 0 还是 1）；步长 4/8 同理用 $0x1111\dots$ / $0x0101\dots$ 这类周期掩码。

`ReverseDense`（整张量按尾轴反转、且所有轴都满取反向）用同样的 Gather，只是下标表换成 $(n-1-k) \times \text{字宽}$（`Muls` 乘负字宽 + `Adds` 平移）。注意这两条路都要求 $unit = 1$ 且 Word 是 2/4 字节：Gather 以字为单位工作，8 字节元素（unit = 2）和 1 字节元素被排除在外。

### 4.7 四槽流水线 VectorFourSlots：包名的由来

当本核区间长度 $> 3 \times tile$ 时，步长 2 / 反转两条向量路径会升级到 `VectorFourSlots`：在原有 input/output 之外再各开一个槽（`extraInBuf`、`extraOutBuf`），组成**输入双槽 + 输出双槽**的四槽流水线：

1. 预热：先把第一 tile 的输入发出去（`PrefetchVector`）；
2. 主循环：处理当前 tile 时，**提前把下一 tile 的输入 DMA 发到另一个输入槽**；向量级（Gather + 清零）读当前输入槽、写当前输出槽；写回走当前输出槽的 MTE3；
3. 事件按槽号配对（`MTE2_V`、`V_MTE2`、`MTE3_V`、`V_MTE3` 各两套），复用同一个槽之前必须等它上一轮的消费者完成——代码里用 `warmupTiles` 计数处理流水线填充期的前两轮（此时还没有「上一轮」可等）。

与 CopyDense 的两槽相比，这里连向量级都被跨 tile 重叠起来：DMA 延迟被下一 tile 的计算盖住。这正是包名 `fourbuf` 的含义，也是它与你之前 v7/v9 那条线（标量读计划 + PackTiles 为主）最大的结构差别：**计划读取仍然是「DMA + 一道栅栏」，但主数据通路已经全面流水线化**。

### 4.8 同步纪律小结

全包的同步只有两种形态：`Fence<event>()`（SetFlag + WaitFlag 同一点成对出现，用于单槽串行路径）和按槽号的 SetFlag/WaitFlag 分离式配对（双缓冲路径）。`PipeBarrier<PIPE_V>()` 出现在向量指令之间（建表、Gather 前后），保证向量流水线内部的先后。读代码时看到 `Fence` 成对出现，就知道那段是串行的；看到带槽号的分离配对，就知道那里有重叠。

---

## 第 5 章 实验汇总（全部在本机 CPU 真实跑过）

脚本：`~/workspace/ssg_fourbuf/exp/exp_all.py`。TensorFlow 本机未安装，`samples/sample.py` 与 reference 的 TF 路径跑不了；实验改用包内 `_numpy_impl`（从 reference.py 原样抽出）作为被测参考，并另写一份独立的慢速实现对拍。

| 编号 | 内容 | 结果 |
| --- | --- | --- |
| E-1 | 手算例 $[3,4]$、begin $[0,1]$、strides $[1,2]$ | 输出与 1.4 节手算矩阵逐元素一致 |
| E-1b | shrink 例（shrink 轴 0、begin 2） | $dy$ 只落第 2 行，其余全 0 |
| E-2 | 随机对拍：独立慢速实现 vs 包内 `_numpy_impl`，300 例（rank 1–4，步长 ±1/±2/3，含 begin/end 掩码与 shrink） | **0 处不一致**（排除了一个有歧义的角落，见第 6 章） |
| E-3 | host tiling 算术的忠实 Python 移植，跑样例 | grain 64 →整行调整→ 120，blockFactor = ubFactor = 120，blocks = 2，key = 1 |
| E-4 | RunCursor 折叠算法的 Python 移植 | 样例 = 两段长 90（dst 30/150）；尾轴步长 2 时段长塌为 1、共 60 段 |

实验的边界：E-2 对拍的是**参考实现之间**的一致性，不是 kernel 本身（kernel 需要 CANN 才能跑）；E-3/E-4 是对 host/kernel 算术的移植复算，证明的是「我读出的规则与代码一致」，不是真机行为。

---

## 第 6 章 要点、常见误解与注意事项

**要点回顾**

1. StridedSliceGrad = 清零 + 散射拷贝，无算术、无累加；dtype 无感的字搬运是全包的根。
2. host 三件套贯彻「不读值」：infershape 不推导形状，tiling 只做静态规划，切片计划由 kernel 在设备侧从 GM 现算。
3. kernel 不读 `end`/`shape` 两个输入：每维个数由 $dy$ 的真实形状给出，`end_mask` 因此无人消费——这是契约，不是遗漏。
4. 通用散射被 RunCursor 折叠成输出地址递增的连续段；段长决定走哪条路：长段流式、短段攒 tile、小区间一条 DMA、等距段向量 Gather。
5. 四槽流水线只在「本核跨度 > 3 个 tile」时启用，小形状根本进不去——判题的小点主要吃的是 TrySmallRuns / PackTiles / StreamRuns 这几条路的固定开销。

**常见误解**

- 「步长 2 的散射慢是因为带宽」：不对。慢在段长塌成 1 后 DMA 条数与同步次数爆炸；Gather 展开解决的正是条数问题。
- 「掩码多所以计划复杂」：计划只消费四个掩码，end_mask 被 dy 形状吸收了。
- 「unit = 2 是给 fp32 的」：不是，unit = 2 只给 8 字节类型（用两个 uint32 字拼一个元素）。

**注意事项（读代码时发现的）**

1. **host UT 期望值是模板占位**（3.4 节）：`"0 1 0 "` 与当前 tiling 输出对不上，真机跑 UT 前先按 E-3 的口径更新期望。
2. **`tiling_key.h` 注释说 2 种模式，实际 3 种**：MODE_2（uint16）是 2 字节类型的专用分发，以 `strided_slice_grad.cpp` 为准。
3. **参考实现的 numpy 兜底有个负步长角落**（E-2 排除项）：当某维负步长且回绕后的 end 恰为 $-1$（即原始 end $= -(n+1)$，例如 $n = 1$、$b = -1$、$e = -2$、$s = -1$）时，兜底实现先把 end 回绕再交给 numpy 切片，numpy 会二次解释 $-1$，得到空选集；而按「回绕后直接用 range 枚举」的读法应含下标 0。本机没有 TF 无法判定哪种与判题 golden 一致——但请注意 kernel 自己不走这条路（它从 dyDims 取个数），受影响的只是本地用兜底生成 golden 的场景，遇到负步长大填充用例时值得警惕。
4. **四槽准入的量级感**：$ubFactor$ 被 $16384/B$ 封顶（fp32 时 4096），四槽要求本核跨度 $> 3 \times tile$，即 blockFactor 至少一万多元素量级才进得去；小形状优化不要盯着这条路。
5. 本机无 CANN/NPU：本文未编译、未计时；包名里的提交号与 A/B 标记说明作者已在平台跑过，但具体分数不在包里，以你下一次提交为准。

---

## 附录 A 复现清单

```bash
# 实验（纯 CPU，需要 numpy）
python3 ~/workspace/ssg_fourbuf/exp/exp_all.py

# 真机（910B + CANN 9.1.0）
source /path/to/cann/set_env.sh
bash build.sh -j4                 # 构建 RUN 包
DEVICE_ID=0 bash build.sh -j4 -e  # 跑样例点并比对输出
bash build.sh -j4 -u              # UT（先更新 host UT 的期望 tiling 数据，见 3.4 节）
```

## 附录 B 练习（附解答要点）

1. 形状 $[5]$，begin $[4]$，end $[0]$，strides $[-2]$：选出的下标与 $dy$ 长度？
   → $m = \lceil (4-0)/2 \rceil = 2$，下标 $\{4, 2\}$。kernel 计划里 start 折算成最低端 2，枚举时输出递增、输入倒序。
2. 样例把第 1 维 begin 改成 0、end 改成 4（整轴取满），RunCursor 的段长变成多少？
   → 四轴全取满且步长 1，段长 = 240 = totalNum，走 CopyDense 整段直通。
3. 为什么步长 2 的向量路径要求 `pos` 与 `tile_` 都是偶数？
   → Gather 的下标表与奇偶掩码是按 tile 起点对齐生成的；若某核的起点奇偶性与全局不一致，掩码的 $0x5555/0xAAAA$ 相位就会反。准入条件把不对齐的情形挡回通用路径。
4. $dy$ 是 int8（1 字节）时为什么进不了 ExpandStrideTwo？
   → Gather 以 GatherWord（2/4 字节）为单位，向量快路径的准入写死 `sizeof(Word) == 2 || 4`；1 字节走通用路径。
