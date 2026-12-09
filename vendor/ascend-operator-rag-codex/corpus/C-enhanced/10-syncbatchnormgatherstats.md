# 第十题 SyncBatchNormGatherStats（CANN 9.1.0 / Ascend 910B）

> 对象：提交号 1211952 的包。验证状态：语义、tiling、参考实现均经 CPU 实验对拍（E-1～E-5）；**未在 910B 上编译或计时，本题无 TBest 记录、无包内成绩**——第一次真机运行即建立基线。注意：包内深度讲解的 Markdown 在第 5.3 节中途截断，本文的 kernel 后段细节以讲解前段、run sheet 与实验记录为准。

## 1. 算子定义与数学语义

分布式 BatchNorm 的统计量拼装步：数据并行下每台设备只看得见自己那份数据，但均值/方差不需要原始数据就能合并——每台设备交出样本数、元素和、元素平方和即可。本算子输入的是已收集好的和与平方和（GatherStats 的 Stats），输出本批均值/逆标准差与更新后的滑动统计量。全部公式**逐通道**成立（$c$ 为通道下标，下文省略）。

输入：

| 角色 | 名称 | 形状 | dtype |
| --- | --- | --- | --- |
| 输入 0 | total_sum | $[N, C]$（或 $[C]$，视为 $N=1$） | fp32 / fp16 |
| 输入 1 | total_square_sum | 同上 | 与输入 0 相同 |
| 输入 2 | sample_count | $[1]$ 或 $[N]$（或标量） | int32 / int64 |
| 输入 3 | mean（滑动均值 $\mu_r$） | $[C]$ | fp32 / fp16 |
| 输入 4 | variance（滑动方差 $\sigma^2_r$） | $[C]$ | 与输入 3 相同 |

属性：`momentum`（$m$，默认 0.1）、`eps`（$\varepsilon$，默认 $10^{-5}$）——这两个属性在 tiling 里通过 `GetAttrs` **真的读了**并写进 tiling 数据（与第八题被丢弃的 reciprocal_scale 正好相反）。

记 $S$ = total_sum 沿设备维求和、$Q$ = total_square_sum 同理、$n$ = sample_count 总和，四个输出为：

$$\text{batch\_mean} = \frac{S}{n}, \qquad \text{batch\_var} = \frac{Q}{n} - \text{batch\_mean}^2$$

$$\text{batch\_invstd} = \frac{1}{\sqrt{\text{batch\_var} + \varepsilon}}, \qquad \text{new\_mean} = (1-m)\,\mu_r + m \cdot \text{batch\_mean}$$

$$\text{new\_var} = \frac{n}{n-1}\, m \cdot \text{batch\_var} + (1-m)\,\sigma^2_r$$

要点：batch_var 用 $E[x^2] - E[x]^2$ 形式（只需 $S$、$Q$ 即可算方差，不用遍历原始数据）；new_var 里的 $\frac{n}{n-1}$ 是 Bessel 校正——batch_var 是有偏口径（除以 $n$）、滑动方差存无偏口径（除以 $n-1$），**该系数只乘本批项，不乘旧值项**。

**本题最特殊的一层：所有输入先过一遍 fp16 网格。** 经 50 条设备用例逐 bin 核对：910B 上内置算子实际跑的是一个 **fp16 内核**，fp32 用例在编译时被自动插入 Cast(fp32→fp16)/Cast(fp16→fp32) 把同一个 fp16 内核包起来。于是数值契约是三段式：① 输入量化——所有浮点输入先舍入到 fp16 网格（fp32 输入变成「最接近的 fp16 值、以 fp32 存放」）；② 中间计算——用 fp32 按上式算（eps 按 fp32 参与；但系数的精度口径见 3.3 的 FloatPair）；③ 输出量化——四个输出再舍入到 fp16 网格后按声明 dtype 写出。

## 2. 参考实现与边界情况

参考实现 `samples/reference.py` 按上述三段契约实现（系数 $\frac{n}{n-1} \cdot m$ 与乘积在参考实现里用 **float64** 精度算——这是 kernel 必须用 FloatPair 补课的原因，见 3.3）。

灾难性实例（作者实测 Test_050，本环境 E-2 复现同一机制）：total_square_sum = 100.001 被 fp16 网格量化成 100.0 后，batch_var **恰好为 0**，batch_invstd $= 1/\sqrt{\varepsilon}$ 是个很大的数；纯 fp32 直算会得到完全不同的结果。E-2 的数字：输入 10000.01 在 fp16 网格上被舍成 10000（fp16 在 10000 附近的间隔是 8），batch_var 从 $10^{-4}$ 变为恰好 0，invstd 从 95.35 变成 316.25。**在这道题里，「精度高」不等于「更接近真值」，而等于「在每一个舍入点上和内置内核完全一致」。**

边界行为（都是语义的一部分，不是 bug）：

- **$n = 1$ → new_var 为 inf**：$\frac{n}{n-1} = \frac{1}{0} = +\infty$，new_var 变成 $\pm\infty$ 或 NaN。参考实现明说与设备实测一致，kernel 注释写明 "deliberately preserves Inf/NaN"——**不要「修」它**（E-4 已验证 count=1 → new_var inf）；
- **batch_var 可以为负且不钳制**：$E[x^2] - E[x]^2$ 是灾难性抵消形式，数值上可能算出负数，此时 $\sqrt{\text{负数}}$ = NaN 并传播到 invstd。参考实现与 kernel **都不做 $\max(\text{var}, 0)$**，照实算——不要自作主张钳制；
- 手算例（E-1 通过）：$C=2$、$N=1$、$n=4$、$m=0.1$、$\varepsilon=10^{-5}$，$S=[10,20]$、$Q=[30,110]$ 时 batch_mean $=[2.5, 5]$、batch_var $=[1.25, 2.5]$；参考实现实际输出的 invstd 等是这些真值落到 fp16 网格上的邻点（如 $0.89443 \to 0.89453125$）；
- 参考实现的覆盖范围有限：它只建模 $N=1$ / sample_count[0] 的视图，而 kernel 对所有行、所有 count 求和（E-3b 验证 $N \in \{2,3,5\}$ 时按行序在网格值上累加与 kernel 口径精确一致；E-3 独立逐通道实现对拍 300 随机例，最坏相对差 5.7e-04 < 1 个 fp16 ulp）。

公开样例（case.json）：fp32，total_sum / total_square_sum 为 $[1,6]$（$N=1$、$C=6$），sample_count 为 int32 的 $[100]$，mean/variance 为 $[6]$，momentum 0.1、eps $10^{-5}$，四输出 fp32 $[6]$——最小规格，只需 1 个核。

dtype 组合：def 注册了 **6 套组合**（统计量 dtype × count dtype 交叉，再叠加 new_* 的两种口径）。原因：平台实际使用的组合无法从外部观测，aclnn 第一段接口按 supportList 匹配、匹配不到直接报参数错误；手头两个依据（原题模板：new_* 恒 fp32、count 可 int32/int64；官方 ops-nn：count 恒 int32、四输出跟随输入）互相冲突，对策是两套口径都注册。配套纪律：new_* 的实际类型由 tiling 从**真实输出描述符**下发（`newOutputIsFloat` 字段），kernel 绝不拿 count 的 dtype 去猜输出类型。

## 3. 实现结构

### 3.1 Host tiling：128 字节 ABI 与严格校验

tiling 产物是一个 **128 字节**固定 ABI 结构体（17 个字段：15 个 int64 + momentum/eps 两个 float；头文件有 `static_assert(sizeof == 128)`，旧的 56B/72B 等布局不能与本版混用），外加 blockDim 与 tilingKey（schMode 只有 0/1：统计量输入 fp16 / fp32）。

**先验证再规划**：tiling 先做严格契约校验——五输入的形状/dtype 关系（square 必须与 sum 同 dtype、var 必须与 mean 同 dtype、count 必须 int32/int64）、四输出形状都等于 $[C]$、batch 输出跟随输入 dtype、new 输出只能是 fp32 或与输入相同——全部读**实际输出描述符**来验，不按 def 注册表推断；再加字节级溢出防护（通道数、$N \times C$ 偏移、count 字节数都用 int64 上限夹过）。任何一项不符直接 `GRAPH_FAILED`。

**通道分核（64 一组，商余分配）**：粒度目标：$N < 16$ 时希望每核约 256 通道，$N$ 更大时降到 64 通道一组（N 大意味着每通道归约工作更重，组切细些）；desired（实际启动核数）$= \min(\text{核数}, \lceil C / \text{粒度} \rceil)$；blockFactor $= \lceil \text{组数} / \text{desired} \rceil \times 64$。kernel 在 Init 里用**同样的商余公式**按实际 block 数重算自己的通道区间 $[start, end)$——host 的 blockFactor 只用来约束 tile 搜索上限，最终所有权以 kernel 重算为准；两边用同一套分配数学，保证「最长的核」与 host 估算的是同一个核。

**SelectUbPlan（启发式搜索）**：每个核要在 UB 里同时放下 sum 与 square 两个 $[\text{行数} \times pitch]$ 矩阵分片（$N>1$ 时再加一个 fp32 转换矩阵）、滑动均值/方差向量、四输出与若干 fp32 工作向量、count 缓冲与 256B 比较掩码。候选 tile $\in \{64, 128, \ldots, \min(\text{blockFactor}, 2048)\}$ 逐个试算：

- pitch：一行在 UB 里的实际跨度，通道数向上对齐到 32B（fp32 为 8 元素、fp16 为 16 元素）；
- rows（rowFactor）：由「总量预算 78×tile + 固定开销之外矩阵区还能装几行」反推，再被三重夹取——行数上限（整行都在本核时可达 512；跨行条纹默认上限 128；4095 是 DMA 合法性上限而不是目标）、$N$ 本身、矩阵总元素 8192；不满 $N$ 的窗口吸附到 64/128/256/512 规整尺寸；
- 打分：主指标 useful = rows × 有效通道数（越大越好），平局依次比 chunk 数（最长核要跑的趟数）、tile 数、tile 大小。

作者注释明说 *"This remains a conservative heuristic; no fitted latency is claimed"*——它保证装得下、合法、负载大致均衡，不保证理论最优。

**四个可选升级（不得缩减主计划）**：主计划定下后依次尝试，每项都必须用 `PlanBytes` 复核预算装得下才开启：① `bufferDepth = 3`（fp16 输入、$N \ge 128$、至少 3 趟：输入队列 2 槽升 3 槽）；② `outputDepth = 3`（fp16 输入、$N \ge 128$、每核至少 3 个通道 tile：输出队列升 3 槽）；③ `countLoadTile` 256 → 最大 1024（预算够：count 的 DMA 批量加大，与归约块大小是两回事）；④ `countReduceTile = 256`（count 总数 ≥ 4096 且预算够：开启向量化精确计数归约）。另有两个编译期 A/B 开关 `SBNGS_ENABLE_LARGE_COUNT_VECTOR` / `SBNGS_ENABLE_FP16_TRIPLE`（默认均 1）：关掉任何一个数值契约不变、只变性能路径。

**样例 tiling（E-5 移植复现）**：$C=6$、$N=1$、fp32、count $[1]$：组数 1，粒度 256 → desired = 1、**blockDim = 1**，blockFactor = 64，tile = 64，有效通道 6，pitch = 8，rowFactor = 1，maxCopyRows = 512；17 字段：channels 6、worldSize 1、countSize 1、blockFactor 64、tile 64、rowFactor 1、momentum 0.1、eps 1e-5、runningFp32 1、countI64 0、newOutputIsFloat 1、matrixPitch 8、countReduceTile 0、bufferDepth 2、countLoadTile 1、outputDepth 2；tilingKey = 1（fp32，与 host UT 期望的 key 一致）。

### 3.2 Kernel 入口：两个模板，其余全靠运行期字段

AIV-only 内核：`schMode == 0` 实例化 `SyncBatchNormGatherStats<half>`，否则 `<float>`——模板参数 T 只表示**统计量输入**的 dtype。count 是 int32/int64、滑动量是 fp32/fp16、new 输出写 fp32/fp16，全部由运行期标志（`countI64`、`runningFp32`、`newOutputIsFloat`）在同一份模板里分支；GM 指针在 Init 里按每种可能的 dtype 各备一份 GlobalTensor 视图，用哪个由标志决定。

### 3.3 Kernel 执行：计数、归约、补偿计算

每核流程：算通道区间 $[start, end)$ → `ReadCount` 求总样本数 $n$ → 算两个补偿系数 → 按 tile 逐段处理通道：`Accumulate` 归约出本段的 $S$、$Q$，`Compute` 产出四个输出。

**以算代同步**：$n$ 是个标量，每个核都独立地把 count 完整读一遍算一遍——与其用 workspace 广播再同步，不如每核冗余算一次，这是归约型算子的常见取舍。

**ReadCount 的「肢解归约」（精确整数求和）**：$n$ 错一点后面全错，而 count 可能是 int64，直接转 fp32 求和会在 $2^{24}$ 以上丢精度。两条路：

- 标量路（count 少或短尾巴）：逐个 `GetValue` 在 int64 里累加；
- 向量路（tiling 开 countReduceTile = 256 且批量 ≥ 256 时）：每个整数**按 16 位拆成肢（limb）**分别求和。int32：低 16 位按无符号、高 16 位按有符号，各做一次 256 元 fp32 `ReduceSum`——每个肢的和最大约 $256 \times 65535 < 2^{24}$，在 fp32 里是**精确整数**，最后在 int64 里按 低 + 高 × 65536 拼回。int64：910B 上 int64 在 UB 里是 uint32 交织存放，先用 `GatherMask` 把 4 个 uint16 肢解交织出来各自归约，再按 $a + b \cdot 2^{16} + c \cdot 2^{32} + d \cdot 2^{48}$ 在 uint64 里拼装（无符号回绕定义良好），最后 `SignedCount` 用取补技巧转回有符号，避免越界强转。

本质：**用 fp32 向量单元做整数运算时，只让它碰 $< 2^{24}$ 的数**，精确性靠拆分保证。

**FloatPair（双单精度，冒充 fp64）**：参考实现里 $\frac{n}{n-1} \cdot m$、$(1-m)$ 等系数是 float64 精度算的，设备没有 fp64 向量运算。kernel 用一对 fp32 $(hi, lo)$ 表示约 48 位尾数的数（hi 主值、lo 误差尾巴）：`PairSum`（Knuth TwoSum：算 $a+b$ 的同时用恒等式把舍入误差恰好回收进 lo）、`PairProduct`（Dekker 分裂：用 $4097 = 2^{12}+1$ 把乘数劈成高低两半，交叉乘积凑出乘法精确误差）、`IntegerPair`（把 int64 的 $n$ 按 65536 拆高低两段再分别转 fp32，避免大整数转 pair 时丢位）。`VarianceCoefficient` 在 pair 上做 $\frac{n}{n-1}$ 的除法（先算 hi 之比得商，再做残差修正）。

## 4. 性能瓶颈分析

1. **归约形态决定下限**：每通道要把 $N$ 行的 sum/square 归约成一行，$N$ 大时是纯搬运+累加的活；SelectUbPlan 的 rows/pitch 决定一趟 DMA 喂多少计算，tile 选小了趟数（chunk 数）上升、固定开销摊不薄，选大了装不下——这正是启发式打分以 useful = rows × 有效通道数为主指标的原因。
2. **每核冗余读 count**：以算代同步在 count 小时划算；count 总数很大（≥ 4096 量级）时每核全量读+归约的成本随核数线性放大，只能靠 countReduceTile 的向量路与 countLoadTile 的批量 DMA 缓解。
3. **fp16 三段契约的转换开销**：fp32 输入要先 Cast 到 fp16 网格、输出再舍回，$N>1$ 时还要一个 fp32 转换矩阵占 UB；fp16 输入 + 大 $N$ 时输入/输出队列深度（bufferDepth/outputDepth 2→3）是藏 DMA 延迟的主要手段，条件不满足（$N<128$）时只能 2 槽。
4. **小 C 时核数闲置**：样例 C=6 只用 1 个核——这类小点拼的是启动与单核流水，不是并行度；tiling 的粒度（256 通道/核）决定了 C 小于几百时 desired 核数都很小，负载均衡不是问题、固定开销才是。

## 5. 专业优化方法

### 5.1 先对齐数值契约，再谈性能

本题的第一性原理：任何优化都不能改变舍入点。输入必须先过 fp16 网格、系数必须走 FloatPair 的 fp64 等效精度、batch_var 不许钳制、n=1 的 inf 必须保留——违反任何一条，输出会在判题容差（rtol/atol 1e-4 的样例口径下，网格化差异是 ulp 量级）之外翻车。改 kernel 计算链前，先用 E-2 型用例（大数 + 微小方差，如 sumsq 10000.01）对拍确认网格行为没变。

### 5.2 用编译期 A/B 开关做单变量实验

`SBNGS_ENABLE_LARGE_COUNT_VECTOR` 与 `SBNGS_ENABLE_FP16_TRIPLE` 就是为判题 A/B 设计的：一次只翻一个开关、数值契约不变、只变性能路径（大 count 向量归约 / fp16 三槽）。这是「一次提交只改一个变量」纪律的工程化写法——优先用现成开关做对照，不要顺手改 tiling 结构。

### 5.3 队列深度升级（tiling 已内置，按条件自动开启）

fp16 输入、$N \ge 128$ 时把输入队列升 3 槽（bufferDepth=3）、输出队列升 3 槽（outputDepth=3），加深预取藏 DMA 延迟。若要调阈值，注意两者的条件不同：输出 tile 数只取决于通道切分、不随 N 的趟数增加，所以 outputDepth 的条件多了「每核至少 3 个通道 tile」；且每项升级都必须复核「不缩减主计划」的预算前提（PlanBytes），不能只改深度数字。

### 5.4 count 归约的向量化（肢解法）

count 总数 ≥ 4096 时开 countReduceTile=256 走 16 位肢解向量归约（原理见 3.3），同时把 countLoadTile 提到 1024 加大 DMA 批量。风险点：肢解的精确性依赖「每肢和 < $2^{24}$」——批量从 256 改大时必须重新验算这个上界（批量 × 65535 < $2^{24}$ 给出批量上限约 256），不能只图快放大批量。int64 路径还要注意 UB 里 uint32 交织的解交织顺序，改动后用大 count（如单值 > $2^{24}$）专门对拍。

### 5.5 SelectUbPlan 的调参边界

tile 候选上限 2048、矩阵总元素上限 8192、rows 上限（512 / 条纹 128）都是有注释依据的保守值。若在某个形状族上 chunk 数过高，先看打分函数里 useful 与 chunk 数的权衡，再动候选集——作者已声明这是启发式而非延迟模型，任何调整都要用目标形状族的真机 A/B 证明，不要凭公式推导断言更快。

## 6. 常见坑与 UT 陷阱

1. **host UT 期望是模板占位**：`tests/ut/op_host/test_sync_batch_norm_gather_stats_tiling.cpp` 的期望 tiling 数据串还是 `"0 1 0 "`（TODO 自认从未更新），与真实 17 字段对不上；同行的 tiling key `1` 是对的。跑 `-u` 前必须先换成推导串（见第 7 节），不要改 tiling 代码迁就占位值。
2. **kernel UT fixture 编译不过**：`tests/ut/op_kernel/test_sync_batch_norm_gather_stats.cpp` 第 103–105 行给 fixture 赋了 `totalNum`、`blockFactor`、`ubFactor` 三个字段——其中 **`totalNum` 与 `ubFactor` 根本不是 `SyncBatchNormGatherStatsTilingData` 的成员**（已在本环境用包自带头文件做语法级编译验证，报错 `has no member named 'totalNum'/'ubFactor'`；两个名字在 `op_kernel/`、`op_host/` 里都不出现，是从模板抄来的残留）。kernel UT 是无条件构建的（`add_subdirectory(op_kernel)`），且 `run.sh` 传给 cmake 的 `ENABLE_INNER_KERNEL_UT` 标志从未被测试源码读取——**没有开关能跳过它**，所以默认 `-u` 即使修好阻塞一也会在 kernel UT 构建处失败；README 说的「默认 -u 跳过内层数值断言」对本包不成立。修法是换成完整的 17 字段 fixture（见第 7 节）；且 fixture 的 tiling 缓冲来自 `GmAlloc`、内容不保证为零，替换时先整体值初始化清零（旧代码只设三个字段，其余是未定义值）。
3. **infershape 比 tiling 严**：infershape 硬性要求 sum 恰好 2 维、count 恰好 1 维且 `count.dim0 == N`、mean/var 恰好 1 维且长度 = C；tiling 接受更宽（sum 可 1 维 $[C]$、count 可标量/$[1]$/$[N]$）。例如 sum 用 $[C]$ 形式、或 $N=4$ 时 count 只给 $[1]$——tiling 能处理、infershape 直接判失败。样例恰好同时满足两边，所以日常跑不出来；改任何一边前先想清判题走哪条路径。
4. **用纯 fp32 算 golden 必然对不上**：不经过 fp16 网格化的参考值与设备口径系统性不同（见第 2 节实例），对拍必须用包内 `reference.py`（已按设备用例对齐），不要自己用 numpy fp32 直算当 golden。
5. **不要「修」n=1 的 inf 与负 batch_var**：两者都是与内置内核一致的既定语义（见第 2 节），钳制 var 或特判 n=1 都会与 golden 分叉。
6. **128B ABI 不可混版**：tiling 结构体头文件有 `static_assert(sizeof == 128)` 并警告旧布局（56B/72B 等）不能混用——host 与 kernel 必须同版编译，单独替换一侧文件时先核对结构体版本。
7. **countLoadTile 与 countReduceTile 是两回事**：前者是 count 的 DMA 批量（1 → 最大 1024），后者是向量归约的开启与块大小（0 / 256）；tiling 注释特意区分，改一个不要顺手动另一个。
8. **样例的 UT 配置口径**：run sheet 的推导串按 UT 配置（64 核 / 262144B UB）算出；样例 C=6 只用 1 核，换到设备配置结论相同，但不要把这个巧合推广到大 C 形状。

## 7. 910B 验证清单

环境：CANN 9.1.0、Ascend 910B3。先装 Python 依赖 `numpy`、`ml_dtypes`（reference 若 import 再加 `torch`/`tensorflow`）。

1. **Build**：`bash build.sh -j4`（默认 `ascend910b`）。成功标志：`build/op_kernel/ascendc_kernels/binary/ascend910b/` 下有 kernel `.o`，且有非空 `build/custom_opp_*.run`。注意 `build.sh` 按源码指纹在源码变化时清 `build/` 全量重编。
2. **先修阻塞一（host UT 期望）**：把 `test_sync_batch_norm_gather_stats_tiling.cpp` 里的 `"0 1 0 "` 换成推导串（尾随空格保留）：

```
6 1 1 64 64 1 3974362539739630797 1 0 1 8 0 2 1 512 2
```

字段含义（128B ABI = 16 个 int64 字序）：channels 6、worldSize 1、countSize 1、blockFactor 64、tile 64、rowFactor 1；momentum 0.1f 与 eps 1e-5f 打包进一个 int64 字（`3974362539739630797`）；runningFp32 1、countI64 0、newOutputIsFloat 1、matrixPitch 8、countReduceTile 0、bufferDepth 2、countLoadTile 1、maxCopyRows 512、outputDepth 2。该串已在本环境用包自带头文件编译、按 UT 执行器同法序列化验证，但**未从真实 UT 运行中观测过**——若 `-u` 打印不同的串，把真串发回，不要改代码迁就推导串。
3. **再修阻塞二（kernel UT fixture）**：把 fixture 第 103–105 行的三行赋值换成完整 17 字段（先值初始化清零）：

```cpp
*tilingData = SyncBatchNormGatherStatsTilingData{};
tilingData->channels = 6;
tilingData->worldSize = 1;
tilingData->countSize = 1;
tilingData->blockFactor = 64;
tilingData->tile = 64;
tilingData->rowFactor = 1;
tilingData->momentum = 0.1f;
tilingData->eps = 1e-5f;
tilingData->runningFp32 = 1;
tilingData->countI64 = 0;
tilingData->newOutputIsFloat = 1;
tilingData->matrixPitch = 8;
tilingData->countReduceTile = 0;
tilingData->bufferDepth = 2;
tilingData->countLoadTile = 1;
tilingData->maxCopyRows = 512;
tilingData->outputDepth = 2;
```

fixture 里已有的 `numBlocks = 1` 与 `ICPU_SET_TILING_KEY(1)` 与样例的 blockDim 1 / key 1 一致，不用改。
4. **UT（`-u`）成功标志**：`NLOHMANN_JSON_INCLUDE_DIR=... GTEST_SOURCE_DIR=... bash build.sh -j4 -u`；`run.sh` 顺序为 host UT → `sample.py generate` → kernel UT → `sample.py verify`。host UT 须产出 tilingKey **1**、blockDim **1**、workspace `{0}` 与第 2 步的数据串；kernel UT 与本包不同于 fourbuf——它**真的跑 kernel 并验数值**（fp32 kernel、AIV、1 block，四输出在 rtol/atol 1e-4 下比对），修好阻塞二后这里的 verify 失败就是真实数值不符，不是 fixture 假象。op_api UT 默认跳过，RUN 包建好后用 `RUN_OP_API_UT=1 DEVICE_ID=0 bash build.sh -u` 单独跑。若 kernel UT 仍编译失败，先 `--make_clean` 清掉 cmake 缓存的失败再重跑。
5. **Device 示例（`-e`）**：`DEVICE_ID=0 bash build.sh -j4 -e`。样例：total_sum $[1,6]$ fp32（100–500，种子 42）、total_square_sum $[1,6]$（1000–5000）、sample_count $[100]$ int32、mean/variance $[6]$（1–10），容差 1e-4。**成功标志**：

```
PASS: batch_mean.bin, mismatched=0/6
PASS: batch_invstd.bin, mismatched=0/6
PASS: new_mean.bin, mismatched=0/6
PASS: new_variance.bin, mismatched=0/6
PASSED
```

verify 失败时先看是哪个输出：batch_mean/batch_invstd 指向统计量路径，new_mean/new_variance 指向滑动更新路径（new_var 的 Bessel 系数只乘本批项）。第一次运行不要动两个 A/B 开关（默认均 1，且对样例都不触发）。
6. **提交后回传**：逐点 µs 并标注 SyncBatchNormGatherStats / 1211952 与点位序号——本题无 TBest 记录，这批时间即基线（包内样例只是第一个 NPU 测试点）。
