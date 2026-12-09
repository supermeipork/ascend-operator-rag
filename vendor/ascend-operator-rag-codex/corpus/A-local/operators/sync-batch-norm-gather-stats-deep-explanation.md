# 第十题 SyncBatchNormGatherStats 深度讲解

> 讲解对象：`SyncBatchNormGatherStats_submission_1211952.zip`（提交号 1211952）
> 开发版本基线：**CANN 9.1.0**（按你的确认）
> 阅读方式：从公式讲起，先讲清"算什么"，再讲 host 怎么切分、kernel 怎么执行。每条关键结论都有可复现的 CPU 实验支撑（第 6 章）；没有 NPU 的环境里无法验证的内容会明确标注。

---

## 第 0 章 先把数学讲清楚：这个算子到底在算什么

### 0.1 背景：分布式 BatchNorm 为什么需要"收集统计量"

BatchNorm 训练时要按**通道**计算整批数据的均值和方差。数据并行训练把一批数据分到多台设备上，每台设备只看得见自己那一份。好在均值和方差不需要原始数据就能合并——每台设备只要交出三个数：样本数、元素之和、元素平方和，全局统计量就能拼出来。这个算子就是拼装的那一步：输入是已经收集好的和与平方和（"GatherStats"里的 Stats 指的就是这些统计量），输出是这一批的均值/逆标准差，以及更新后的滑动统计量（running statistics）。

### 0.2 输入量与五个公式

对每个通道 $c$（下面的公式都逐通道成立，先把通道下标省掉）：

- $S$ = `total_sum`（各设备之和再沿设备维求和后的总和；输入本身是 $[N, C]$ 矩阵，$N$ 是设备维）；
- $Q$ = `total_square_sum`（平方和，同上）；
- $n$ = `sample_count` 的总和（输入是 $[1]$ 全局计数或 $[N]$ 逐设备计数）；
- $\mu_r, \sigma^2_r$ = 输入的滑动均值 `mean` 与滑动方差 `variance`；
- $m$ = `momentum`（默认 0.1），$\varepsilon$ = `eps`（默认 $10^{-5}$）。

四个输出依次是：

$$
\text{batch\_mean} \;=\; \frac{S}{n}
$$

$$
\text{batch\_var} \;=\; \frac{Q}{n} - \text{batch\_mean}^2
$$

$$
\text{batch\_invstd} \;=\; \frac{1}{\sqrt{\text{batch\_var} + \varepsilon}}
$$

$$
\text{new\_mean} \;=\; (1-m)\,\mu_r + m \cdot \text{batch\_mean}
$$

$$
\text{new\_var} \;=\; \frac{n}{n-1}\, m \cdot \text{batch\_var} + (1-m)\,\sigma^2_r
$$

逐条理解：

- **batch_var 用的是"平方的均值减均值的平方"**，即 $\mathrm{E}[x^2] - \mathrm{E}[x]^2$。这正是只需要 $S$ 和 $Q$ 就能算方差的原因——不用再遍历原始数据；
- **invstd** 是归一化时真正要乘的量（除以标准差 = 乘它的倒数），$\varepsilon$ 防止方差为 0 时除零；
- **new_mean / new_var 是指数滑动平均**：新统计量 = 旧值占 $(1-m)$、本批值占 $m$；
- **new_var 里多了一个 $\frac{n}{n-1}$**：batch_var 是"有偏"方差（除以 $n$），滑动方差存的是"无偏"口径（除以 $n-1$，即 Bessel 校正），所以写回前要乘这个换算系数。注意它只乘在本批项上，不乘旧值项。

两个边界行为是**语义的一部分**，不是 bug：

- $n = 1$ 时 $\frac{n}{n-1} = \frac{1}{0} = +\infty$，new_var 会变成 $\pm\infty$ 或 NaN——参考实现明说这与设备实测一致，kernel 还专门写了注释"deliberately preserves Inf/NaN"；
- batch_var 在数值上可能算出**负数**（$\mathrm{E}[x^2] - \mathrm{E}[x]^2$ 是著名的灾难性抵消形式：两个大数相减得到小数，误差可能让它变负）。此时 $\sqrt{\text{负数}}$ = NaN 并传播到 invstd。参考实现和 kernel **都不做 $\max(\text{var}, 0)$ 钳制**——照实算，是这类算子对拍时的常见坑：不要自作主张"修好"它。

### 0.3 本题最特殊的一层：所有输入先过一遍 fp16 网格

上面是"数学上"的公式。但这个包的参考实现开头就声明了一件通过 50 条设备用例逐 bin 核对出来的事实：

> **910B 上内置算子实际跑的是一个 fp16 内核。fp32 用例在编译时被自动插入 Cast(fp32→fp16) / Cast(fp16→fp32)，把同一个 fp16 内核包起来。**

于是这个包要复刻的数值契约是三段式的：

1. **输入量化**：所有浮点输入先舍入到 **fp16 网格**（fp16 输入恒等；fp32 输入每个值先变成"最接近的 fp16 值、再以 fp32 存放"）；
2. **中间计算**：用 fp32 按第 0.2 节公式计算（eps 按 fp32 参与）；
3. **输出量化**：四个输出再舍入到 fp16 网格，然后才按声明的 dtype 写出（fp32 用例写出的也是 fp16 网格上的值）。

为什么这层如此要命，参考实现给了一个实例（作者实测的 Test_050）：total_square_sum = 100.001 被量化成 100.0 后，batch_var **恰好为 0**，batch_invstd $= 1/\sqrt{\varepsilon}$ 是个很大的数；而如果按纯 fp32 直接算，会得到完全不同的结果。第 6 章实验 E-2 用我自己构造的数字复现了同一机制：输入 10000.01 在 fp16 网格上被舍成 10000（fp16 在 10000 附近的间隔是 8！），batch_var 从 $10^{-4}$ 变成恰好 0，invstd 从 95.35 变成 316.25。**结论先行：在这道题里，"精度高"不等于"更接近真值"，而等于"在每一个舍入点上和内置内核完全一致"。**

还有一个与之配套的细节：参考实现在算 new_var 的系数 $\frac{n}{n-1} \cdot m$ 和乘积时用的是 **float64** 精度。设备上没有 fp64 向量运算，kernel 怎么补这一课，是第 5.3 节的主角。

### 0.4 手算例子（实验 E-1，真实运行通过）

取 $C = 2$、$N = 1$、$n = 4$、$m = 0.1$、$\varepsilon = 10^{-5}$：$S = [10, 20]$，$Q = [30, 110]$，$\mu_r = [1, 2]$，$\sigma^2_r = [3, 4]$。

| 量 | 通道 0 | 通道 1 |
|---|---|---|
| batch_mean $= S/n$ | 2.5 | 5 |
| batch_var $= Q/n - \text{mean}^2$ | $7.5 - 6.25 = 1.25$ | $27.5 - 25 = 2.5$ |
| batch_invstd | $1/\sqrt{1.25001} \approx 0.89443$ | $1/\sqrt{2.50001} \approx 0.63245$ |
| new_mean | $0.9 \times 1 + 0.1 \times 2.5 = 1.15$ | $0.9 \times 2 + 0.1 \times 5 = 2.3$ |
| new_var | $\frac{4}{3} \times 0.1 \times 1.25 + 0.9 \times 3 = 2.8667$ | $\frac{4}{3} \times 0.1 \times 2.5 + 0.9 \times 4 = 3.9333$ |

参考实现的实际输出是 $[2.5, 5]$、$[0.89453125, 0.6323242]$、$[1.1503906, 2.3007812]$、$[2.8671875, 3.9335938]$——注意后三组都不是手算的"真值"，而是真值落到 fp16 网格上的邻点（例如 $0.89443 \to 0.89453125$）。这就是第 0.3 节那层量化在输出端的样子。

### 0.5 公开样例

`samples/case.json`：fp32 输入，total_sum / total_square_sum 是 $[1, 6]$（$N = 1$，$C = 6$），sample_count 是 int32 的 $[100]$，mean / variance 是 $[6]$，momentum = 0.1、eps = $10^{-5}$，四个输出都是 fp32 的 $[6]$。这是最小规格的用例——第 3 章会算出它只需要 **1 个核**。

---

## 第 1 章 输入、输出与六套 dtype 组合

### 1.1 五个输入、四个输出（`op_host/sync_batch_norm_gather_stats_def.cpp`）

| 角色 | 名称 | 形状 | dtype |
|---|---|---|---|
| 输入 0 | total_sum | $[N, C]$（或 $[C]$，视为 $N=1$） | fp32 / fp16 |
| 输入 1 | total_square_sum | 同上 | 与输入 0 相同 |
| 输入 2 | sample_count | $[1]$ 或 $[N]$（或标量） | int32 / int64 |
| 输入 3 | mean | $[C]$ | fp32 / fp16 |
| 输入 4 | variance | $[C]$ | 与输入 3 相同 |
| 输出 0/1 | batch_mean / batch_invstd | $[C]$ | 跟随统计量输入 dtype |
| 输出 2/3 | new_mean / new_variance | $[C]$ | 见下文的组合表 |

### 1.2 为什么注册了六套组合

def 文件头的长注释把来历写得很坦白：**平台实际使用的 dtype 组合无法从外部观测**，而 aclnn 的第一段接口会按 supportList 匹配组合，匹配不到直接报参数错误。手头的两个依据还互相冲突——原题模板说 new_* 恒为 fp32、count 可 int32/int64；官方 ops-nn 说 count 恒 int32、四输出跟随输入。作者的对策是**两套口径都注册**，共 6 个组合（统计量 dtype × count dtype 的交叉，再叠加 new_* 的两种口径），由 aclnn 按实际传参匹配。与之配套的纪律在 kernel 侧：new_* 的实际类型由 tiling 从**真实输出描述符**下发（`newOutputIsFloat` 字段），kernel 绝不拿 count 的 dtype 去猜输出类型——注释原话是"不拿 sample_count dtype 做无依据的推断"。这种"契约不可观测时，把可能性全注册、再以运行期描述符为准"的做法，是这道题 host 侧最大的特点。

### 1.3 属性：这次是真的读了

`momentum`（默认 0.1）与 `eps`（默认 $10^{-5}$）在 tiling 里通过 `GetAttrs` 读出并写进 tiling 数据（两个 float 字段）。和第八题那个被硬编码丢弃的 `reciprocal_scale` 正好相反——这道题的属性链路是通的。

---

## 第 2 章 InferShape：输出都是 [C]，但它的形状规则比 tiling 更严

`sync_batch_norm_gather_stats_infershape.cpp` 的规则：四个输出的形状都等于 mean 的形状 $[C]$；同时它**硬性要求**：sum/square 必须恰好是 2 维、count 必须恰好是 1 维且 `count.dim0 == sum 的 N`、mean/var 必须是 1 维且长度等于 C。

而 tiling（第 3 章）接受的范围更宽：sum 可以是 1 维 $[C]$（$N=1$ 兼容形式）、count 可以是标量 / $[1]$ / $[N]$。**两处 host 代码对"合法形状"的口径不一致**：例如 sum 用 $[C]$ 形式、或 $N = 4$ 时 count 只给 $[1]$ 全局计数——tiling 能处理，infershape 会直接判失败。样例（$[1,6]$ + count $[1]$，$N=1$）恰好同时满足两边，所以日常跑不出来；这是第 7 章清单里的一项，改任何一边之前要先想清楚判题走的是哪条路径。

---

## 第 3 章 Host 侧 Tiling：在 128 字节的盘子里排兵布阵

tiling 产物是一个 **128 字节**的固定 ABI 结构体（17 个字段：15 个 int64 + momentum/eps 两个 float；头文件里有 `static_assert(sizeof == 128)`，注释还警告旧的 56B/72B/… 布局不能与本版混用），外加 blockDim 与 tilingKey（schMode 只有 0/1：统计量输入是 fp16 还是 fp32）。

### 3.1 先验证，再规划

tiling 先做一轮严格的契约校验：五输入的形状关系、dtype 关系（square 必须与 sum 同 dtype、var 必须与 mean 同 dtype、count 必须是 int32/int64）、四个输出的形状都等于 $[C]$、batch 输出跟随输入 dtype、new 输出的类型只能是 fp32 或与输入相同——而且这些都是读**实际的输出描述符**来验的，不是按 def 的注册表推断。再往后还有字节级溢出防护（通道数、$N \times C$ 字节偏移、count 字节数都用 int64 上限夹过）。任何一项不符直接 `GRAPH_FAILED`，不给 kernel 留含糊空间。

### 3.2 通道分核：64 一组，商余分配

切分的基本单位是 **64 个通道一组**：

- 粒度目标：$N < 16$ 时希望每核约 256 通道，$N$ 更大时降到 64 通道一组（$N$ 大意味着每通道的归约工作更重，组就切细些）；
- `desired`（实际启动核数）$= \min(\text{核数}, \lceil C / \text{粒度} \rceil)$；
- `blockFactor` $= \lceil \text{组数} / \text{desired} \rceil \times 64$，是 host 侧给每核的通道上限。

有意思的是 kernel 在 `Init` 里会用**同样的商余公式**（组数对实际 block 数取商、余数前几核多一组）重新算一遍自己的通道区间 $[start, end)$——host 的 blockFactor 只用来约束第 3.3 节的 tile 搜索上限，最终所有权以 kernel 的重算为准。两边用同一套分配数学，是为了保证"最长的核"和 host 估算的是同一个核。

### 3.3 SelectUbPlan：一个诚实的启发式搜索

每个核要在 UB 里同时放下：sum 与 square 两个 $[行数 \times pitch]$ 矩阵分片（外加 $N > 1$ 时一个 fp32 转换矩阵）、滑动均值/方差向量、四个输出与若干 fp32 工作向量、count 缓冲和 256 B 的比较掩码。`SelectUbPlan` 在 tile 候选 $\{64, 128, \ldots, \min(\text{blockFactor}, 2048)\}$ 上逐个试算：

- **pitch**：一行在 UB 里的实际跨度，通道数向上对齐到 32 B（fp32 是 8 个元素、fp16 是 16 个）；
- **rows（rowFactor）**：先用"总量预算 78×tile + 固定开销之外，矩阵区还能装几行"反推，再被三重夹取——行数上限（整行都在本核时可达 512；跨行条纹默认上限 128，注释说 4095 是 DMA 合法性上限而不是目标）、$N$ 本身、矩阵总元素 8192；不满 $N$ 的窗口还会**吸附**到 64/128/256/512 这些规整尺寸；
- **打分**：主指标 `useful = rows × 有效通道数`（越大越好，代表一趟搬运喂饱多少计算），平局时依次比 chunk 数（最长核要跑的趟数）、tile 数、tile 大小。

作者在注释里专门写了 *"This remains a conservative heuristic; no fitted latency is claimed"*——这是启发式，不是拟合出来的延迟模型。读这类代码时要分清：它保证的是**装得下、合法、负载大致均衡**，不保证某个形状下是理论最优。

### 3.4 四个"不得缩减主计划"的可选升级

主计划定下后，tiling 还会依次尝试四项升级，每项都必须在**不缩小矩阵、不改变主切分**的前提下用 `PlanBytes` 复核预算装得下才开启：

| 升级 | 条件要点 | 作用 |
|---|---|---|
| `bufferDepth = 3` | fp16 输入、$N \ge 128$、至少 3 趟 | 输入队列从 2 槽升 3 槽，预取更深 |
| `outputDepth = 3` | fp16 输入、$N \ge 128$、每核至少 3 个通道 tile | 输出队列升 3 槽（注释：重复的 N 趟数不会产生更多输出 tile，所以条件与输入侧不同） |
| `countLoadTile` 256 → 最大 1024 | 预算够 | count 的 DMA 批量加大（与下面的归约块大小是两回事，注释特意区分） |
| `countReduceTile = 256` | count 总数 $\ge 4096$ 且预算够 | 开启第 5.2 节的向量化精确计数归约 |

文件顶部还有两个编译期开关 `SBNGS_ENABLE_LARGE_COUNT_VECTOR` / `SBNGS_ENABLE_FP16_TRIPLE`，注释说就是留给判题 A/B 对比用的：关掉任何一个数值契约不变、只变性能路径——这是"一次提交只改一个变量"纪律的工程化写法。

### 3.5 样例走一遍（实验 E-5 验证）

样例 $C = 6$、$N = 1$、fp32、count $[1]$：组数 $= 1$，粒度 256 → desired $= \min(64, \lceil 6/256 \rceil) = 1$，**blockDim = 1**；blockFactor $= 64$；tile 候选只有 64，有效通道 6，pitch $= \lceil 6/8 \rceil \times 8 = 8$，rows 被 $N = 1$ 夹到 1，maxCopyRows $= 512$（整行都在本核）。最终 17 个字段：channels 6、worldSize 1、countSize 1、blockFactor 64、tile 64、rowFactor 1、momentum 0.1、eps 1e-5、runningFp32 1、countI64 0、newOutputIsFloat 1、matrixPitch 8、countReduceTile 0、bufferDepth 2、countLoadTile 1、outputDepth 2；tilingKey $= 1$（fp32）。host UT 期望的 key 正是 1 ✓，但它期望的 tiling 数据字符串是 `"0 1 0 "`——只有 3 个数，明显是模板占位符，与真实的 17 字段对不上（第 7 章）。

---

## 第 4 章 Kernel 入口：两个模板，其余全靠运行期字段

`sync_batch_norm_gather_stats.cpp` 是 AIV-only 内核：`schMode == 0` 实例化 `SyncBatchNormGatherStats<half>`，否则 `<float>`——模板参数 T 只表示**统计量输入**的 dtype。count 是 int32 还是 int64、滑动量是 fp32 还是 fp16、new 输出写 fp32 还是 fp16，全部由 tiling 的运行期标志（`countI64`、`runningFp32`、`newOutputIsFloat`）在同一份模板里分支。GM 指针在 Init 里按每种可能的 dtype 各备了一份 GlobalTensor 视图，用哪个由标志决定。

---

## 第 5 章 Kernel 执行：计数、归约、补偿计算

### 5.1 总流程

每个核：先算自己通道区间的 $[start, end)$（第 3.2 节的商余分配）→ `ReadCount` 求出总样本数 $n$（**每个核都独立地把 count 完整读一遍算一遍**——$n$ 是个标量，与其用 workspace 广播再同步，不如每核冗余算一次，这是归约型算子常见的以算代同步）→ 算好两个补偿系数（第 5.3 节）→ 按 tile 逐段处理通道：`Accumulate` 归约出本段的 $S$、$Q$，`Compute` 产出四个输出。

### 5.2 ReadCount：整数求和必须精确，于是有了"肢解归约"

$n$ 错一点，后面所有公式全错，而且 count 可能是 int64——直接转 fp32 求和会在 $2^{24}$ 以上丢精度。kernel 给了两条路：

- **标量路**（count 少、或短尾巴）：逐个 `GetValue` 在 int64 里累加；
- **向量路**（tiling 开 `countReduceTile = 256` 且批量 ≥ 256 时）：把每个整数**按 16 位拆成肢（limb）**再分别求和。对 int32：低 16 位按无符号、高 16 位按有符号，各做一次 256 元的 fp32 `ReduceSum`——每个肢的和最大约 $256 \times 65535 < 2^{24}$，在 fp32 里是**精确整数**，最后在 int64 里按 $\text{低} + \text{高} \times 65536$ 拼回。对 int64：910B 上 int64 在 UB 里是 uint32 交织存放的，先用 `GatherMask` 把 4 个 uint16 肢逐个解交织出来，各自归约，再按 $a + b \cdot 2^{16} + c \cdot 2^{32} + d \cdot 2^{48}$ 在 uint64 里拼装（无符号回绕是定义良好的），最后 `SignedCount` 用取补技巧转回有符号，避免任何越界强转。

这套写法的本质是：**用 fp32 向量单元做整数运算时，只让它碰 $< 2^{24}$ 的数**，精确性靠拆分保证，而不是靠运气。

### 5.3 FloatPair：用两个 fp32 冒充一个 fp64

第 0.3 节留的问题：参考实现里 $\frac{n}{n-1} \cdot m$ 和 $(1-m)$ 这些系数是 fp64 精度算的，设备没有 fp64 向量运算。kernel 的解法是经典的**双单精度（double-single）算术**：用一对 fp32 $(hi, lo)$ 表示一个约 48 位尾数的数，$hi$ 是主值、$lo$ 是误差尾巴。三个基本件：

- `PairSum`（Knuth 的 TwoSum）：算 $a + b$ 的同时用恒等式把舍入误差**恰好**回收进 $lo$；
- `PairProduct`（Dekker 分裂）：用 $4097 = 2^{12} + 1$ 把每个乘数劈成高低两半，交叉乘积凑出乘法的精确误差；
- `IntegerPair`：把 int64 的 $n$ 先按 65536 拆成高低两段再分别转 fp32，保证大整数转成 pair 时不丢位（注释：避免把舍入过的 INT64_MAX 转回去）。

`VarianceCoefficient` 在 pair 上做**除法** $\frac{n}{n-1}$：先算商 $q = hi$ 之比，再用一
...[truncated 14068 chars]