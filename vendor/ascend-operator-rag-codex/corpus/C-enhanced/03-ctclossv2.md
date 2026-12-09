# 题目 3：CtcLossV2（tuned round6）

> 环境基线：Ascend 910B（`build.sh` 默认 `COMPUTE_UNIT=ascend910b`），CANN 9.1.0，AIV-only，2 个模板 key（schMode 0 = resident；schMode 1 = general / bucketed）。
> 验证状态总览：P0 补丁（resident 上限 31→32）仅完成 **host 侧验证**（`driver.py` 复刻 host 路由与 UB 核算，63 项检查通过；补丁脚本可从原包逐字节复现）；**内核未在本机编译、无设备计时**。原方向文档中"上限 31→47"的说法已被实现过程**证伪并修正**，见 5.1。

## 1. 算子定义与数学语义

CtcLossV2 计算 CTC（Connectionist Temporal Classification）损失的前向递推部分。给定每时间步的对数概率 `log_probs`（形状 [T, N, C]，T 为时间步数，N 为 batch，C 为类别数含 blank），每个样本的目标序列长度为 S，其扩展状态序列长度为：

$$U = 2S + 1$$

（目标符号之间插入 blank）。前向变量 $\alpha_t(u)$ 满足递推：

$$\alpha_0(u) = \text{log\_probs}_0(\text{label}(u)), \quad u \in \{0, 1\}$$

$$\alpha_t(u) = \text{log\_probs}_t(\text{label}(u)) + \text{logaddexp}\big(\alpha_{t-1}(u),\ \alpha_{t-1}(u-1),\ [\alpha_{t-1}(u-2)\ \text{仅当状态 } u \text{ 非 blank 且与 } u-2 \text{ 符号不同}]\big)$$

全部在对数域计算。样本损失为最后一步两个末态的 logaddexp，再按 `zero_infinity` 等选项处理；输出包括完整的 `log_alpha` 表 [T, N, U]（声明输出，样例逐元素校验，rtol/atol 1e-4）与每样本损失（neg_log_likelihood）。

关键结构性质：

- **递推在 t 上严格串行**，单个样本内无法跨核切分；并行度只有 batch：`blockDim = min(coreNum, batch)`。batch 小于核数的点，按构造就有核空闲。
- 数值边界是刻意与内置 TIK 实现逐位对齐的：-inf 窗口、NaN 传播、`zero_infinity`、`CanAccumulateOnScalar` 守卫都是有意为之，**不可做数值捷径**。

## 2. 参考实现与边界情况

- 包内样例：T=10，N=1，C=5，S=8 → U=17，落在 resident 路径。判题点位只要 T、S 或 batch 变大，就会按该顺序掉出 resident 的门（见第 3 节的"悬崖"）。
- 边界情况：
  - 目标长度 S=0（空目标）：U=1，只有 blank 状态。
  - `input_lengths` 小于 T：样本有效帧数以长度为准，尾部 alpha 行按语义零填充（general 路径的 `ZeroRange` / 尾部清零）。
  - 长度张量为 int64 时占 2 个 word（标志 `CTCLOSSV2_TARGET_LENGTH_INT64` 及"宽度不同"位），读取长度的代码必须区分。
  - 损失为 inf 的样本：`zero_infinity` 决定是否清零，不可擅自改动。
  - resident 单状态子路径 `TryRunSingleState` 只覆盖 ≤61 帧的情形，其内部位操作有硬上限（见 5.1 的 UB 分析）。

## 3. 实现结构

### 3.1 路径模型（务必先弄清 key 与路径的对应）

本包只有 2 个 schMode，但有 3 条路径，映射关系是：

- **schMode 0 ⇔ resident**，仅此一条；
- **schMode 1 同时承载 bucketed 与 general**，两者靠 tiling 字段 **`blockFactor` 区分：`blockFactor = 0` 为 bucketed，`blockFactor ≥ 1` 为 general**。

只看 key 判断路径会误判，这是本包最常见的读码错误。

| 路径 | Key | Host 门限（`ctc_loss_v2_tiling.cpp`） | 行为 |
|---|---|---|---|
| Resident | 0 | `CanKeepSequenceResident`：batch=1，T ≤ 256，最大目标长度 ≤ 31（补丁后 32），log_probs ≤ 64 KiB，UB 方程 ≤ 90% UB | 整个 log_probs + 整个 alpha 表驻留 UB；输入合并载入；一次多块写出（`CopyCachedAlpha`）；含单状态子路径（`TryRunSingleState`，≤61 帧） |
| Bucketed | 1 且 blockFactor=0 | batch=1，T ≥ 16，staged chunk ≥ general chunk | 8 行一桶（`CTCLOSSV2_SEQUENCE_BUCKET_ROWS`），2 个 lp 槽 + 2 个 alpha-out 槽，当前桶递推时预取下一桶 |
| General | 1 且 blockFactor ≥ 1 | 兜底 | 按样本跨核切分；每样本：标量读长度、建偏移表、逐行 `LoadRow` + `ComputeRow` + `WriteRow`（每行写回 GM）、alpha 尾部零填充 |

### 3.2 内核数据流（general 路径为例）

- `Process` 按样本分工；每样本先 `ReadLength` 逐个以 `DataCopyPad` + `S_MTE2`/`MTE2_S` 同步对读取 `target_length`（`ScanMaxTargetLen` 虽已按 2048 word 分块批量载入求 sMax，但每样本读取仍在）。
- `ComputeRow` 是 round6 的调优核心：打包前驱的 Gather + 三路 Exp 的 log-add；其快速条件为 `tripleExp = packed && packedStride <= THREE_EXP_MAX_STRIDE`，其中 `THREE_EXP_MAX_STRIDE = (64/3)/8*8 = 16`，且 `packed` 要求 U ≤ `PACKED_PREDECESSOR_MAX_STATES = 32`。

## 4. 性能瓶颈分析

1. **路径悬崖**：三条路径效率 resident ≫ bucketed ≫ general，而门限是硬悬崖。点位落在哪个路径，比路径内任何微调都重要；S 或 T 刚过门限的点会整段掉级。
2. **general 路径的逐行固定成本**：每行一次 `LoadRow`（自带同步对）、每样本的偏移表工作与逐个标量读长度——都是随 T 重复的标量/同步开销。batch 点上若每样本 T×U 很小，这些串行读取（而非递推本身）是最大的单项成本，与 PadV3Grad 中 AddRun 两侧硬同步对是同一种串行模式。
3. **triple-Exp 快速条件的命中率**：`ComputeRow` 的快慢取决于 `packed` 与 `packedStride <= 16` 是否实际成立；掉出条件意味着每 chunk 3 次独立 `Exp` + 额外 Gather，按行按 chunk 乘以 T 放大。
4. **并行度 = batch**：batch < 核数时其余核全程空闲；alpha 零填充等与递推无关的工作也被串行压在 1–4 个拥有样本的核上。
5. **bucketed 路径的桶边界**：每个桶边界付一次预取等待 + 输出槽等待（`MTE3_V`）；桶越小边界越多。

## 5. 专业优化方法

### 5.1 P0 补丁（已实现）：resident 目标长度上限 31 → 32（**不是 47**）

补丁包 `CtcLossV2_round6_P0_Resident_S32_910B.zip`，核心改动一行：`code/op_host/ctc_loss_v2_tiling.cpp` 中 `MAX_RESIDENT_TARGET_DIM` 31 → 32。S=32 的点（batch 1，T ≤ 256，log_probs ≤ 64 KiB，UB 方程 ≤ 90%）由 bucketed/general 改走 resident（key 0）。

**⚠ 对原方向文档的修正：31 → 47 不安全，已被证伪。** 原 directions 文档（03-CtcLossV2 的 P0-1）曾建议先把上限抬到 47。实现时发现内核中有两处硬性的 64 位/32 位上限，使 47（乃至 33）不安全：

1. **`traceMask` 是 `uint64_t`**（resident 路径的 `BuildOffsets<true>`，`code/op_kernel/ctc_loss_v2.h`）。最坏 `traceSize = 2S − 1`：S=32 → 63（最大移位 63，安全）；S=33 → 65，`1ULL << traceSize` 在 traceSize ≥ 64 时是**未定义行为**，窗口推进位丢失。resident 主循环里的 `(traceMask >> remain)`（remain < traceSize）同样会踩到。
2. **`TryRunSingleState` 的 `repeated` 是 `uint32_t`**，`repeated |= 1u << i`，i 最大到 S−1：S=32 → i ≤ 31（安全）；S=33 → `1u << 32` 未定义行为。

两处上限一致：**32 是不改内核所能取的最大安全上限**。把 `traceMask` 扩到 128 位/双字、`repeated` 扩到 64 位是另一个更大的改动，本补丁未做。补丁仅把内核里两处写着"31"的注释更新为 32 并注明原因，无内核逻辑变更。

**连带修正：host UB 方程在 S=32 处少算。** `CanKeepSequenceResident` 原先把 `stateBytes` 写死为 `64 * (OFFSET_BYTES_PER_STATE + CHUNK_BYTES_PER_ELEM) = 1792 B`，注释称偏移表与状态 scratch 各占一个 64 元素块——这只在 `CeilAlign(2S+1, 64) = 64` 即 S ≤ 31 时成立。S=32 时偏移表是 128 元素，`InitVectorScratch()`（由 `RunCachedSample()` 惰性调用）实际分配 **2304 B**（t1/t2/t3/mx 1024 + shift 256 + jump/label 2×128×4 = 1024）。补丁把 host 公式改为 `maxStatesPad * OFFSET_BYTES_PER_STATE + VEC_ALIGN * CHUNK_BYTES_PER_ELEM`（`maxStatesPad = CeilAlign(2S+1, 64)`），经驱动验证与内核在 S = 8、31、32 处的真实 scratch 完全一致。不修的话，守卫会在补丁新放行的形状上恰好少算 512 B（相对于约 235,930 B 的 90% UB 守卫虽小，但守卫就不再准确）。

**验证（host 侧）**：`driver.py` 复刻 host 路由与 scratch 核算，**63 项检查通过**；扫描（C = 5/29/128，T = 10/64/128/256）显示恰好 11 个形状改变路径，全部为 S=32（第 12 个 C=128/T=256 对所有 S 都已超过 64 KiB log_probs 上限）。原 S=8 的 host UT 用例不变；新增 S=32 用例 `ctc_loss_v2_1`，期望 tiling `"50 1 64 10 1 5 32 0 0 0 0 "`，key 0。`apply_patch.py` 从原 round6 包可逐字节复现补丁 zip（`diff -ru` 干净）。

**收益范围（必须说清）**：只惠及 **S=32、batch=1** 的点。若判题点没有 S=32，本补丁测不出任何变化；花 910B 运行之前，先确认判题点实际用哪些 S 值。

### 5.2 后续方向（未实现，按优先级）

- **P0-2：general 路径批量读长度**。内核 `Process` + `ReadLength`（`ctc_loss_v2.h`）：batch > 1 时把本核样本范围内的 `target_lengths` 与 `input_lengths` 一次性 DMA 进已有的 `lenBuf_`（已分配 2048 word），样本循环内从 UB 读值，消除逐样本的 `DataCopyPad` + 同步对。风险低：长度只读、缓冲已存在；注意 int64 长度占 2 word 的情形（相关标志位）。
- **P1-1：bucketed 桶行数 8 → 16**。改 `CTCLOSSV2_SEQUENCE_BUCKET_ROWS`；host 的 `CalcStagedChunkElems` 由它派生 `STAGED_ROWS = 2 * bucketRows`，UB 不够的点会自动停选 bucketed。风险低–中：某些中 T 点可能因此掉到 general，A/B 时要按点记录路径而不只看总时间。
- **P1-2：审计并放宽 triple-Exp 打包条件**。先插桩（host 日志或计数构建）统计判题相关形状实际产生的 (U, packedStride) 组合；若常见家族卡在 stride 24，把上限扩一个 PREFIX 块（8），并确认 `ComputeRow` 中 `packedScratch` / `shiftScratch` / `jumpScratch` 的别名在更宽 stride 下仍互不重叠。代码注释自承这段别名很 delicate，禁止盲目放宽；改后用 kernel UT 验证精度输出相等。
- **P1-3：用空闲核做 alpha 零填充**。batch < coreNum 时，让空闲核按 GM 偏移分担 `log_alpha` 零填充的连续区间（与递推无关、天然可并行、区间不重叠则无需跨核同步）。**明确的非目标**：不要试图把 t 递推本身跨核切分——它是串行的，任何"并行 CTC 前向"方案都会改变数值或 -inf 窗口语义。
- **P2-1：general 路径逐行写回改双缓冲行暂存**。暂存 2 行、算第 t 行时写出第 t−1 行（bucketed 路径的 2 输出槽已证明此模式，属回移植）。只惠及大 T 且 batch > 1 的 general 点，是三条路径中最窄的家族，最后做。
- **P2-2（列出以防重复提出，默认跳过）**：小 batch 时跳过 `ScanMaxTargetLen`——U 必须在一次启动内全局一致（它定义 alpha 行 stride），扫描语义上必需；且 batch ≤ 2048 word 时本就是一次 DMA，收益极小。除非 profiling 显示扫描在关键路径上，否则不做。

### 5.3 明确不要做的事

- 不要动 log-add 数值、`Exp` 求值或 `CanAccumulateOnScalar`：精度失败的代价大于任何省下的时间。
- 不要裁剪或压缩 `log_alpha` 写出：它是声明输出，样例逐元素校验（1e-4）。
- 不要在未复核 `CHUNK_BYTES_PER_ELEM` 核算的情况下抬 general 路径的 `MAX_CHUNK`（4096）：chunk 缓冲有 5 个张量深（t1/t2/t3/mx + offsets），`CalcChunkElems` 的 UB 方程是它们不溢出 UB 的唯一保证。

## 6. 常见坑与 UT 陷阱

- **key 相同不等于路径相同**：schMode 1 下 bucketed 与 general 靠 `blockFactor` 区分（0 = bucketed）。A/B 记录时必须同时记 key 与 `blockFactor`，否则会把"点换了路径"误读为"路径内变快/变慢"。
- **"把上限常数抬高"前先查内核位宽**：31→47 的教训是 host 门限只是政策常数，内核里的 `uint64_t traceMask` 与 `uint32_t repeated` 才是物理上限。任何抬门限的改动，都要先在内核中找出随该量增长的位操作与表大小。
- **host UB 方程与内核实际分配要对账**：S=32 处 1792 B vs 2304 B 的少算说明，host 守卫里的"固定块大小"假设会随上限变化而失效；改门限时要把 host 公式在边界值（旧上限、新上限）逐一与内核 `InitVectorScratch` 的实际分配核对。
- **抬 resident 门限的失败模式是设备上 UB 溢出，不是变慢**：每次抬高后，先用自造的最大可驻留形状跑一遍 `-e` 再信任它。
- **新增 UT 用例要与旧用例并存**：补丁新增 `ctc_loss_v2_1`（S=32），`-u` 时必须新旧两例都过；只过新例可能意味着旧路径被误改。

## 7. 910B 验证清单（CANN 9.1.0）

```bash
source <CANN 9.1.0>/set_env.sh
bash build.sh -j4
bash build.sh -j4 -u        # 新例 ctc_loss_v2_1 与旧例必须都通过
bash build.sh -j4 -e        # device 0；另加一个自造的最大可驻留 S=32 形状
```

- 前置确认：先核对判题点实际使用的 S 值集合——没有 S=32 就不要为 P0 补丁花运行时间。
- 每点记录**所走路径**（resident / bucketed / general，含 key 与 `blockFactor`）：门限改动只有真正让点换了路径才算数。
- A/B：≥20 次运行取中位数；仅当 S=32 家族提升 >3% 且其他家族回退 ≤3% 时保留；回传每点时延与每点路径。
- msprof 检查：P0-2 看标量流水占比（batch 点应下降）；P1-1 看 MTE2/MTE3 占比；P1-2 看向量流水占比。
