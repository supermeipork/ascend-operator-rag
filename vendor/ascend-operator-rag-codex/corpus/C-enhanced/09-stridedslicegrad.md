# 第九题 StridedSliceGrad · fourbuf 版（CANN 9.1.0 / Ascend 910B）

> 对象：fourbuf 包（提交号 1319203，2026-11-15），这是**当前**的 StridedSliceGrad 代码，取代旧 v7/v9 线；两条线的结果必须分开记录，不要混入旧线的 tracker 行。验证状态：语义/tiling/游标均经 CPU 实验对拍（E-1～E-4，随机 300 例 0 不一致，但排除了一个有歧义的负步长角落，见第 6 节）；**未在 910B 上编译或计时**。成绩基线：判题点 1–5 的 TBest = 3.96 / 3.66 / 3.61 / 3.62 / 3.70 µs（平均 3.71）；旧线 v7 基线 = 5.46 / 5.43 / 4.97 / 5.56 / 4.99 µs。

## 1. 算子定义与数学语义

StridedSliceGrad 是 TensorFlow `strided_slice` 的反向算子。前向按 (begin, end, strides) 从张量 $x$ 抽出带步长的子张量；反向拿到子张量的梯度 $dy$，把它**散射回** $x$ 的形状，没被抽中的位置全部补 0。

- 输入：`shape`（原张量形状）、`begin`、`end`、`strides`（四个整数张量，各自可独立为 int32 或 int64）、`dy`（上游梯度，14 种 dtype）；
- 属性：`begin_mask`、`end_mask`、`ellipsis_mask`、`new_axis_mask`、`shrink_axis_mask`（均 OPTIONAL、默认 0）；
- 输出：`y`，形状由 `shape` 给出，dtype 与 dy 相同。

一维语义：原轴长度 $n$，参数 $(b, e, s)$（$s \ne 0$），前向选出的下标是等差数列 $I(b,e,s) = \{b + ks\}$（直到越过 $e$），个数

$$m = \max\left(0,\ \left\lceil \frac{e-b}{s} \right\rceil\right)$$

（$s<0$ 时分子分母同号，同一公式成立）。用公式前先做 TF 规范化：① 掩码覆盖（begin_mask 第 $i$ 位为 1 时忽略 $b_i$，正步长取 0、负步长取 $n_i-1$；end_mask 同理取 $n_i$ / $-1$）；② 负下标回绕（$b<0 \Rightarrow b += n$，$e$ 同理）；③ 按方向截断（$s>0$ 截到 $[0,n]$，$s<0$ 截到 $[-1, n-1]$，其中 −1 是「走到下标 0」的哨兵）。

反向是前向 gather 的转置——scatter：先把 $y$ 全部清零，再把 $dy$ 每个元素放回它被抽走的位置。两个决定全包形态的推论：

- **不需要加法**：前向抽取是下标单射，同一输出位置至多被写一次——纯拷贝，无 atomic、无累加（与第六题 PadV3Grad 的多对一折叠求和相反）；
- **不需要看数据的值**：每个输出元素要么是 0、要么是某个 dy 元素的逐字节复制。全程**没有一次浮点运算**，kernel 可以对 dtype 无感、按「字」搬运。

五个掩码的作用：begin/end_mask 忽略对应参数取整段；ellipsis_mask 把一位展开成若干整轴（展开轴数 = $r -$ 实际给出的轴数）；new_axis_mask 在 dy 里多出一维长度 1、不占输出轴；shrink_axis_mask 把该维抽成单个位置 $b_i$、dy 里没有这一维。

样例（case.json）：$x$ 形状 $[2,4,5,6]$，begin $[0,1,0,0]$，end $[2,4,5,6]$，strides 全 1，无掩码 → dy 为 $[2,3,5,6]$（180 元素），y 为 $[2,4,5,6]$（240 元素）；只有第 1 维第 0 行被跳过，y 中 60 个元素为 0，其余是 dy 原样搬运。

## 2. 参考实现与边界情况

参考实现 `samples/reference.py`：TF golden + 一个 numpy 兜底实现（TF 不接受的两类构造走兜底 `_numpy_impl`）。本机无 TensorFlow，CPU 实验用兜底实现作被测参考、另写独立慢速实现对拍（E-2：300 随机例，rank 1–4、步长 ±1/±2/3、含 begin/end 掩码与 shrink，**0 处不一致**，一个角落除外，见第 6 节）。

关键边界：

- **每维选多少个由 dy 的形状直接给出**——这是 kernel 不读 end 的契约基础（见第 3 节）；
- 负步长轴：计划里把起点折算到最低端（`low += (count-1) * step`），枚举时输出地址永远递增、只有输入侧倒着走；
- $dyNum = 0$（前向抽了空集）：输出全零；
- shrink 轴：位置固定为规范化后的 $b_i$（负数回绕、截断到 $[0, n-1]$），不消耗 dy 轴；
- 步长为 0 时 kernel 兜底成 1 并把步长截断到 $\pm 2^{40}$（防御性，合法输入不会出现）。

## 3. 实现结构

### 3.1 Host 三件套：少读、少算、只做静态规划

设计主线：**host 侧读不到参数值**。在 aclnn 单算子路径下，tiling/infershape 阶段拿到的输入张量数据不可靠（包内注释记录了实测的空指针、非法指针、垃圾内容三种翻车方式），所以切片计划必须搬到 kernel 内部在设备侧现算。

- **def**：用 `DataTypeForBinQuery` 把 $2^4 \times 14 = 224$ 种组合收敛成 **1 份二进制**：四个索引输入无论 int32/int64 都映射到 INT32 查询，14 种 dy 全部映射到 FLOAT 二进制。真实信息改由 tiling 运行时下发：索引位宽放 `indexIs64[3]`（begin/end/strides 各一份），数据字宽放 `unit`。
- **infershape**：**故意不读任何张量值**——输出 shape 沿用调用方给的，只把输出 dtype 推导为 dy 的 dtype。输出形状取决于 `shape` 张量的值，而这个阶段取值不可靠；与其冒险读，不如不读。
- **tiling**：只用 shape / attr / dtype 做静态规划：totalNum、dyNum（带 int64 溢出检查）、rank、dyRank、dims[8]、dyDims[8]、vectorLen（begin 长度，截断到 32）、masks[5]、indexIs64[3]、unit 与 tilingKey、blockFactor、ubFactor、blockDim；workspace 固定 0。注意 ubFactor 用写死的 $16384 / B$ 上限（B 为元素字节数），**没有读 ubSize**——tile 数据量封顶 16KB。

### 3.2 Tiling 算术：grain、整行启发式、三种字宽

分核粒度 `grain`（单位：元素，B 为元素字节数）：

$$grain = \begin{cases} 1024 / B & dyNum = 0\ \text{或}\ dyNum < totalNum/4\ \text{或}\ rank = 1 \\ 128 / B & \text{一般情况且} B = 1 \\ 256 / B & \text{一般情况且} B \ge 2 \end{cases}$$

直觉：输出里零占绝大多数（散射稀疏）时活儿主要是写零，粒度放大减少分核开销；稠密时粒度小些让更多核有活。

字宽模式（kernel 只按寻址字宽分发模板）：

| dy 字节宽 | tilingKey | Word 类型 | unit |
| --- | --- | --- | --- |
| 1（int8/uint8） | MODE_0 | `uint8_t` | 1 |
| 2（fp16/bf16/int16/uint16） | MODE_2 | `uint16_t` | 1 |
| 4（float/int32/uint32/complex32） | MODE_1 | `uint32_t` | 1 |
| 8（double/int64/uint64/complex64） | MODE_1 | `uint32_t` | 2 |

8 字节类型用两个 uint32 字拼一个元素，所以只需 3 份模板实例。（`tiling_key.h` 文件头注释写「共 2 种」，是注释滞后，以 `.cpp` 分发为准。）

**整行启发式**：无 ellipsis/new_axis/shrink、$rank = dyRank > 1$、且 $totalNum \le 4096/B$（小输出）时，从最后一维往前找「dy 与 y 等长」的连续后缀轴，把 grain 改成一个完整外层行的长度（条件：落在 $[grain, 2\cdot grain]$ 内且字节数 32 对齐）——让一整行连同它的零段落在同一个核里，避免一行被两核劈开、各自再付一遍固定开销。

然后 $grains = \lceil totalNum / grain \rceil$，$perCore = \lceil grains / cores \rceil$，$blockFactor = perCore \times grain$，$ubFactor = \min(16384/B,\ blockFactor)$，$blocks = \lceil grains / perCore \rceil$。每个核负责输出线性地址上连续的 $[pos, last)$ 一段。

**样例 tiling（E-3 移植复算）**：y $[2,4,5,6]$ fp32、64 核（UT 配置）：totalNum=240、dyNum=180 ≥ 240/4，走一般情形 grain $= 256/4 = 64$；整行调整：后缀等长轴为第 3、2 维，row $= 6 \times 5 \times 4 = 120 \in [64,128]$ 且 $120 \times 4 = 480$ 是 32 的倍数 → grain = 120；grains=2，perCore=1，**blockFactor = ubFactor = 120，blocks = 2**——2 个核，每核恰好一整行（90 拷贝 + 30 零）。

### 3.3 Kernel：设备侧建计划（BuildPlan）

`Init` 只记 `unit_`、存 begin/strides 的 GM 裸指针、给 dy/y 建 GlobalTensor。**`shape` 和 `end` 两个 GM 地址在 Init 参数表里直接被匿名参数吞掉——kernel 根本不读它们**。合法性：每一维选多少个由 dy 的真实形状（host 抄进 `dyDims`）直接给出，必然与 end/mask 的效果一致；计划只需回答「第一个元素在哪」（begin + 规范化）与「相邻元素隔多远」（stride）。所以 tiling 传进来的五个掩码里，kernel 只消费 begin / ellipsis / new_axis / shrink 四个，**`end_mask` 被任何人消费——这是契约，不是遗漏**。

`SlicePlan` 每输出轴三个数：`start`（第一个被选中下标，已规范化）、`stride`、`dyAxis`（对应 dy 的哪一轴，shrink 轴为 −1）。两条建计划路径：

- **BuildRegularPlan（快路径）**：无 ellipsis/new_axis/shrink 且 rank = dyRank 时走它。begin、strides 用两次 `DataCopyPad` 搬进 UB 的 `idxBuf_`（每槽 64B，只搬实际轴数），一道 `MTE2_S` 栅栏等 DMA 落地，再标量逐轴读值、调 `SetSliceAxis` 规范化；
- **BuildPlan（全路径）**：先算 ellipsis 展开几轴，再按掩码逐项推进（ellipsis 插入恒等轴、new_axis 只推进 dy 轴号、shrink 记固定位置）；begin/strides 只在真的会被用到时才 DMA（掩码全覆盖的轴连搬都不搬）。

### 3.4 RunCursor：把多维散射折叠成连续段

计划建好后，散射被重述为**输出线性地址上的一串连续段（run）**，每段对应 dy 里的一串连续元素，`RunCursor` 按输出地址递增枚举。折叠规则（从最内轴向外）：某轴步长为 1 或个数为 1 时其贡献可乘进当前段长；只有当它**取满整轴**时外层才允许继续折叠，否则段间会出现空洞，折叠必须停，该轴成为游标的「进位轴」（count、dstStep、srcStep）。每核只负责 $[pos, last)$，Init 时用自顶向下逐轴整除一步算出第一个相交的段（含段被核边界劈开的情形），不用从头枚举。

样例折叠（E-4 复算）：轴 3（6 个、取满）× 轴 2（5 个、取满）→ 段长 30；轴 1 是 3 个但整轴长 4、没取满，但步长为 1 仍可乘进段长 → 90，折叠到此为止；轴 0 成为唯一进位轴（dstStep=120、srcStep=90）。最终**两段、长 90、dst = 30 与 150、src = 0 与 90**。反例：样例最后一维改步长 2，段长立刻塌成 1、共 60 个单点段——这就是步长 2 必须有专门向量路径的原因。

### 3.5 Process 分流树与七条搬运路径

`Process()` 的顺序即优先级：① 本核区间为空 → 返回；② dyNum = 0 → `StreamRuns` 全程写零；③ totalNum = dyNum = 1 → 单元素直通（一读一写两条 DMA）；④ 建计划；⑤ **向量快路径**（仅 Word 为 2/4 字节且 unit = 1）：尾轴步长 2 → `ExpandStrideTwo`（或四槽版），尾轴步长 −1 且 dyNum = totalNum（整张量反转）→ `ReverseDense`（或四槽版），尾轴步长 4/8 → `ExpandSparsePowerOfTwo`，准入还要满足对齐条件与全图形状核验；⑥ 通用路径：区间 ≤ 1024 字节且能装进一个 tile → `TrySmallRuns`；第一段就是全图恒等拷贝 → `CopyDense`；段长 ≥ 8 → `StreamRuns`；否则 → `PackTiles`。

- **CopyDense**（整段恒等拷贝）：把平时放零的 outputBuf 当第二个输入槽，两槽交替，一槽被 MTE3 写出时另一槽被 MTE2 填入；事件标志按槽号配对（`MTE2_MTE3` / `MTE3_MTE2` 各两套）——全包最朴素的双缓冲；
- **StreamRuns**（通用流式）：段外写零（零来自一块只清一次、反复复用的零 tile）；段内 `Load → Fence → Store → Fence` 直通。其批量优化 `StreamBatch`：一串等间距完整段恰好「输入侧连续、输出侧等距」时，用一条 blockCount = batch（上限 32）的多块 DMA 搬完所有段，再用一条多块 DMA 把零 tile 盖住段间空隙——把 $O(\text{段数})$ 条 DMA 压成 2 条；
- **PackTiles**（短段/反向段）：输出 tile 先整块清零，把落进 tile 的所有段逐字标量散射进去，最后一次写回。dy 侧用「页缓存」：按 tile 对齐把 dy 一页页 DMA 进 UB、页内标量 `GetValue` 随机读，避免对 GM 做细粒度访问。段越碎，这条路相对 StreamRuns 越划算；`PackGroup` 是它对单点段成组的加速；
- **TrySmallRuns**（小区间专用）：争取一条 DMA 读 + 一条 DMA 写搞定。用 `DataCopyPad` 的硬件填充把目标在 32B 块内的左右未对齐部分以 0 补齐（「段 + 它在块内的零边」一次搬完），块间零用标量 `Duplicate` 补；区间内有多个等距段（≤ 8 个）时还能用一条多块 DMA 一次全搬。装不下退回 **TryBucketedSpans**：逐段带 pad 的 DMA 放进同一输出 tile（最多 8 段、段间 32B 块不许重叠），空隙清零，仍是一条写回；
- **向量 Gather 展开**（步长 2/4/8 与反转）：反过来用 Gather——dy 连续读入 UB，下标表把每个元素撒到输出 tile 的等距位置（下标表只建一次：`CreateVecIndex` 生成序号，移位得到源下标与字节偏移），没被选中的空洞位置用带掩码的 `Duplicate` 清零（步长 2 的掩码是交替位模式 0x5555…/0xAAAA…，取决于起点奇偶；步长 4/8 用 0x1111…/0x0101… 类周期掩码）。`ReverseDense` 的下标表换成 $(n-1-k) \times$ 字宽。

### 3.6 四槽流水线 VectorFourSlots（包名由来）

当**本核区间长度 > 3 × tile** 时，步长 2 / 反转两条向量路径升级到 `VectorFourSlots`：在原有 input/output 之外再各开一个槽（extraInBuf、extraOutBuf），组成输入双槽 + 输出双槽：预热先发出第一 tile 的输入；主循环处理当前 tile 时提前把下一 tile 的输入 DMA 发到另一个输入槽；事件按槽号配对（`MTE2_V`、`V_MTE2`、`MTE3_V`、`V_MTE3` 各两套），复用槽前必须等它上一轮的消费者完成（用 `warmupTiles` 计数处理流水线填充期）。与 CopyDense 的两槽相比，这里连向量级都被跨 tile 重叠起来，DMA 延迟被下一 tile 的计算盖住。

同步纪律小结：全包只有两种同步形态——`Fence<event>()`（SetFlag + WaitFlag 同一点成对，单槽串行路径）与按槽号的分离式 SetFlag/WaitFlag 配对（双缓冲路径）；向量指令之间用 `PipeBarrier<PIPE_V>()`。看到 Fence 成对出现就是串行段，看到带槽号的分离配对就是有重叠的段。

## 4. 性能瓶颈分析

1. **固定开销主导小点**：判题形状很小（样例输出 240 元素），总耗时 µs 级。启动、读参数（两次 DMA + 一道栅栏建计划）、同步的固定成本占比极高；四槽流水线要求本核跨度 > 3 × tile，而 ubFactor 被 $16384/B$ 封顶（fp32 时 4096），即 blockFactor 要一万多元素量级才进得去——**小形状根本进不了四槽**，判题小点主要吃 TrySmallRuns / PackTiles / StreamRuns 这几条路的固定开销。优化小点不要盯四槽。
2. **段长塌陷**：步长 ≥ 2 时连续段长塌成 1，通用路径下 DMA 条数与同步次数随段数爆炸——慢的不是带宽，是条数。Gather 展开解决的正是条数问题。
3. **单槽串行段**：StreamRuns 段内是 Load → Fence → Store → Fence 直通，DMA 延迟裸露；只有等距整段能被 StreamBatch 合并，不规则段形无重叠可言。
4. **标量散射**：PackTiles 对碎段逐字标量写，段数多时标量流水成为瓶颈；页缓存只解决了 GM 细粒度读的问题，没解决标量写的条数。

## 5. 专业优化方法

### 5.1 计数从 dy 来：计划不读 end（结构性简化）

kernel 建计划只读 begin/strides，每维个数取自 dyDims。这省掉了一次 end 的 DMA 与它带来的全部规范化分支，也让 end_mask 天然被吸收。条件：host 必须把 dy 的真实 shape 原样抄进 tiling（dyDims 可信）；风险：若某条调用路径下 dyDims 与 end/mask 实际效果不一致，错误会静默——这是契约依赖，改 host 时先核对这条。

### 5.2 RunCursor 段折叠

把多维散射折叠成输出地址递增的连续段，是全包的性能地基：段长决定路径（长段流式、短段攒 tile、小区间一条 DMA、等距段 Gather）。折叠的合法性条件必须守住：只有「步长 1 或个数 1」可乘进段长，只有「取满整轴」才允许外层继续折叠——放宽任何一条都会把空洞误并进段里、写错数据。

### 5.3 StreamBatch 多块 DMA 合并

等间距整段满足「输入侧连续、输出侧等距」时，一条多块 DMA（blockCount ≤ 32）搬完所有段 + 一条多块 DMA 盖零空隙。适用形状：内层轴取满、外层等距的规则散射。改动风险：blockCount 上限与 gap 参数按元素/字节的单位要与 DataCopyPad 的描述一致，错一位整批错位。

### 5.4 DataCopyPad 硬件填充处理小区间（TrySmallRuns）

利用 DataCopyPad 在 32B 块内左右补 0 的硬件行为，把「拷贝段 + 块内零边」合并成一次搬运，整个小区间做到一读一写。条件：本核区间 ≤ 1024 字节且能装进一个 tile；多段时还要求等距且 ≤ 8 段（否则退 TryBucketedSpans，且段间 32B 块不许重叠）。这是判题小点最可能命中的路径，固定开销优化优先落在这里。

### 5.5 Gather 展开 + 周期掩码清零（等距散射）

步长 2/4/8 或整张量反转时，用 Gather 把连续读入的 dy 撒到等距输出位置，再用周期位掩码 Duplicate 清空洞。准入条件必须严格守：Word 为 2/4 字节、unit = 1、本核起点 `pos` 与 `tile` 都是步长的倍数——掩码的 0x5555/0xAAAA 相位按 tile 起点对齐生成，某核起点奇偶性与全局不一致时相位会反，所以不对齐的情形必须挡回通用路径。1 字节与 8 字节（unit=2）类型被排除在外，走通用路径。

### 5.6 四槽流水线（大跨度才启用）

本核跨度 > 3 × tile 时启用输入/输出各双槽，把 DMA 延迟藏进下一 tile 的计算里。注意准入量级（见第 4 节）：小形状进不去，不要把为旧线（v7/v9）准备的 v10「去掉尾部栅栏」候选改动未经测试就叠到 fourbuf 上——先用 msprof 看点 1 的时间到底花在哪一段（若 fourbuf 的点位时间已接近 TBest 的 ~3.6µs 量级，启动 + host tiling + 缓冲初始化可能就是地板）。

### 5.7 零 tile 复用与双槽恒等拷贝

StreamRuns 的零来自一块只清一次的零 tile，避免每段空洞都重新生成零；CopyDense 把零缓冲借作第二输入槽做双缓冲恒等拷贝——都是「缓冲复用换重叠/省指令」的低成本手法，改动时注意事件标志必须按槽号配对，不能串槽。

## 6. 常见坑与 UT 陷阱

1. **负步长 −1 哨兵角落**：当某维负步长且回绕后的 end 恰为 −1（即原始 end $= -(n+1)$，例如 $n=1$、$b=-1$、$e=-2$、$s=-1$）时，参考实现的 numpy 兜底会先把 end 回绕再交给 numpy 切片，numpy 二次解释 −1 得到**空选集**；而按「回绕后直接用 range 枚举」的读法应含下标 0。E-2 对拍时明确排除了这个角落，本机无 TF 无法判定哪种与判题 golden 一致。注意 kernel 自己不走这条路（它从 dyDims 取个数），受影响的只是**本地用兜底生成 golden** 的场景；但判题点 1–5 都是正步长、end_mask=0，这个角落不可见——**提交 fourbuf 前先花几分钟构造负步长 raw end $= -(n+1)$ 的用例，分别对 reference.py 与字面 TF 读法核对，并确认判题点族里有没有负步长/end_mask 的点**。一次失败的提交会覆盖排行榜分数，这正是李盛杰队在平台上「前 5 点过、后面因 mask 语义失败」的同类风险。
2. **host UT 期望值是模板占位**：`tests/ut/op_host/test_strided_slice_grad_tiling.cpp:48` 的期望 tiling 数据串还是 `"0 1 0 "`（文件 TODO 自认从未更新），key=1 是对的、数据串对不上。跑 `-u` 前必须先换成推导值（见第 7 节）；UT 红了不要去改 tiling 代码迁就占位值。
3. **kernel UT 的 fixture 只填了 3 个字段**：kernel UT fixture 只设 totalNum = blockFactor = ubFactor = 4、其余全零（TODO 同样自认模板来源），且默认 `-u` 跳过内层数值断言——默认 `-u` 通过只是「构建 + host tiling」检查，不是 kernel 数值证明；kernel UT 的 verify 失败单独看是含糊的，要报告、不要直接断定 device kernel 错。真正的数值关口是 `-e`。
4. **注释滞后两处（无害）**：`tiling_key.h` 头注释说 2 种字宽模式、实际 3 种；以 `strided_slice_grad.cpp` 的分发为准。
5. **op_api UT 默认跳过**：需要 device 上下文，RUN 包构建完成后用 `RUN_OP_API_UT=1 DEVICE_ID=0 bash build.sh -u` 单独跑。
6. **两条线不要混**：fourbuf（1319203）的逐点时间单独建行记录，与旧 v7/v9 线的待补截图、v10 候选互不相干。

## 7. 910B 验证清单

环境：CANN 9.1.0、Ascend 910B3。先装 Python 依赖 `numpy`、`ml_dtypes`（reference 若 import 再加 `torch`/`tensorflow`）。

1. **Build**：`bash build.sh -j4`（默认 `ascend910b`）。成功标志：`build/op_kernel/ascendc_kernels/binary/ascend910b/` 下有 kernel `.o`，且有非空 `build/custom_opp_*.run`。
2. **先修 host UT 期望（否则 `-u` 必红）**：把 `test_strided_slice_grad_tiling.cpp:48` 的 `"0 1 0 "` 换成推导串（尾随空格保留）：

```
240 120 120 180 17179869188 4294967300 0 0 0 0 0 0 0 2 4 5 6 0 0 0 0 2 3 5 6 0 0 0 0
```

字段含义：totalNum 240、blockFactor 120、ubFactor 120、dyNum 180；两个打包 int64（rank 4 + dyRank 4 → 17179869188；vectorLen 4 + unit 1 → 4294967300）；indexIs64 `0 0 0`；masks 五个 0；dims `2 4 5 6`、dyDims `2 3 5 6`。该串已在本环境用包自带头文件编译序列化验证（232 字节 = 29 个 int64，与 UT 执行器同法），但**未从真实 UT 运行中观测过**——若 `-u` 打印出不同的串，把真串发回，不要改代码迁就推导串。
3. **Host UT（`-u`）成功标志**：样例（y $[2,4,5,6]$ fp32、dy $[2,3,5,6]$、全掩码 0）产出 tilingKey **1**、blockDim **2**、workspace `{0}` 与上面的数据串。kernel UT 的读法见第 6 节第 3 条。
4. **Device 示例（`-e`）**：`DEVICE_ID=0 bash build.sh -j4 -e`。**成功标志**：

```
PASS: y.bin, mismatched=0/240
PASSED
```

样例散射结构是两段长 90 的拷贝（dst 30 与 150）+ 60 个零；若 verify 失败，先看错的是零段还是拷贝段——这能区分是零 tile 路径还是 run 路径的问题。
5. **提交前**：先做第 6 节第 1 条的负步长角落检查再提交；提交后回传逐点 µs（标注 fourbuf / 1319203），对 TBest 3.96 / 3.66 / 3.61 / 3.62 / 3.70 µs 量差距。
