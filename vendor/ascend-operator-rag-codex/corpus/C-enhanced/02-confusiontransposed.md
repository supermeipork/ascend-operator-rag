# 题目 2：ConfusionTransposeD（R6S split_rows）

> 环境基线：Ascend 910B（`build.sh` 默认 `COMPUTE_UNIT=ascend910b`），CANN 9.1.0，AIV-only，20 个模板 tiling key（schMode 0–19：低 2 位 = 元素宽度 1/2/4/8 B，高位 = 布局路径）。
> 验证状态总览：本文两项 P0 结论均由 **host 侧真实路由代码**驱动大规模形状扫描得到（P0-1：12,366 个形状；P0-2：3,708 个形状），属 host 验证；**内核未在本机编译、无任何设备计时**。其中 P0-1（抬高 FAST UB）已被**证伪**，见第 5 节的显著说明，切勿执行。

## 1. 算子定义与数学语义

ConfusionTransposeD 按给定的维度置换（perm）重排张量：输出的第 $i$ 个轴对应输入的第 $\text{perm}[i]$ 个轴，元素值不变，只改变布局：

$$y[i_0, i_1, \dots, i_{r-1}] = x[i_{\text{perm}^{-1}(0)}, \dots]$$

等价表述：对输入坐标 $j$，其元素落到输出坐标 $j'$，其中 $j'_{\text{perm}[k]} = j_k$。dtype 不变，无算术运算。

- 输入：张量 `x`（rank 1–4 为本包覆盖范围），属性 `perm` 为输入轴的一个排列。
- 输出：shape 为 `x.shape[perm]` 的张量。
- 名字之下其实是**两个算子**，时间模型完全不同：
  - **拷贝情形**（perm 只搬移整块连续数据，含 split-rows）：纯 DMA，时间 = 固定开销 + burst 数，与 ConcatD 同理。
  - **转置情形**（最后一轴与某个连续轴交换）：时间 = DMA burst（短、一侧跨步）+ UB 内重排——≤4 B 类型用 `TransDataTo5HD`，8 B 类型用 `Gather`，回退路径用标量 `GetValue/SetValue`。910B 上重排由向量流水在 32×32 tile（`CTD_TILE_EDGE = 32`）上完成，因此 **tile 数与每 tile 的标量设置**是一阶成本；且每个任务描述符都要按 rank 做除法/取模解码，标量流水很忙。

## 2. 参考实现与边界情况

- 参考语义等价于 NumPy 的 `transpose(x, perm)`。
- 包内样例：`[2,3,4,5]` fp32，perm `[0,2,1,3]`（transpose_first），120 个元素的转置——落在 MATRIX 或通用路径（取决于核数），不在任何快速路径上。
- 边界情况：
  - 恒等 perm 或仅合并连续轴：host 的 `MakePlanFromShape` 会把连续轴合并、形状塌缩到更低 rank（恒等形状塌缩为 rank 1），随后按拷贝处理。
  - 8 B 类型（int64/uint64/double）：重排只能用 Gather，且需要 `gather64` 标志；该标志仅当某 tile 的 rows·cols ≥ 128 时才置位，小 tile 永远拿不到。
  - 平面（plane）≤ 64 元素的 8 B 转置走 DENSE 路径（key 19），整平面入 UB、一次 Gather 完成。
  - tile 元素数 ≤ 16 的小转置：出厂版本走标量回退（见第 5 节 P0-2）。

## 3. 实现结构

### 3.1 路径清单（R6S 出厂状态，共 20 个 key）

| 路径 | Key | 内核入口 | Host 门限 | 说明 |
|---|---|---|---|---|
| 通用拷贝 | 0–3 | `ConfusionTransposeD<T>` buffered / 1-slot | 兜底 | TPipe + TBuf，槽数 1/2/4 按任务数与 UB 定 |
| 通用转置 | 0–3 | 同类，`RunFourSlotTranspose` / `RunBuffered<true>` | 兜底 | 32×32 tile，4 槽时手工 4 事件流水线 |
| FAST 拷贝 | 4–7 | `CopySmall` | 总量 ≤ 32 KiB（`CTD_FAST_MAX_BYTES`），UB 预算 **5,120 B**（`CTD_FAST_UB_BYTES`），≤32 核，每核 1 任务 | 最便宜的拷贝路径：每核 1 次 DataCopyPad + 1 次同步 + 1 次写出，无 TPipe |
| MATRIX 转置 | 8–11 | `CopyMatrix` | 总量 ≤ 256 KiB，UB ≥ 32,896 B，≤64 核，每核 1 tile，tile 宽在 32→128 间搜索 | host 预计算每核任务（source/target/rows/cols） |
| BUCKET 拷贝 | 12–15 | `CopyBuckets` | rank ≥ 3，每核 ≤4 组 | 把最多 4 个跨步行组并成一次 staged load |
| MATRIX_BATCH 转置 | 16–18 | `CopyMatrixBatch` | ≤4 B 类型，tasks ≤ 192 **且 ≤ cores×4**，2 槽 | host 把每个 tile 打包成一个 uint64；每 tile 开销最低 |
| DENSE 转置（8 B） | 19 | `CopyDense` | plane ≤ 64 元素（`CTD_DENSE_MAX_WORDS = 128` words） | 整平面入 UB，**一次** Gather 完成整个转置 |

schMode 与路径的关系：schMode 0/1 为 resident 以外的两类区分要结合 `blockFactor` 看（见 CtcLossV2 的路径模型说明不适用于本算子；本算子的 key 高位直接编码布局路径）。

### 3.2 Host 计划与内核数据流

- Host 计划在 `confusion_transpose_d_plan.h`：`MakePlan` 依次尝试 `MakeFastPlan`、`MakeBucketPlan`、MATRIX / MATRIX_BATCH 计划，最后落通用计划；`MakePlanFromShape` 先做连续轴合并与 rank 塌缩。
- FAST 路径的任务把 source/target 编码为 `uint16_t`——这决定了 FAST 总量上限的物理来源（见 5.1）。
- 通用转置路径在内核侧逐任务解码描述符：`DescribeTranspose` 与 `SourceRowOffset` 对每个任务按 rank 循环做 `%` / `/` 解码外层坐标并累加 stride。
- `CopyMatrix` 的 `PermuteMatrix` 与通用路径的 `VectorTranspose` 共用同一套"未用 lane 别名到有效行 + 写出裁剪到 rows×cols"的部分 tile 处理机制。

## 4. 性能瓶颈分析

1. **小转置 tile 的标量回退**：`RunTask` 中 `(sizeof(T)==8 && !gather64) || rows*cols <= 16` 时走 `ScalarTranspose`——标量 `GetValue/SetValue` 双重循环，外加一对 `MTE2_S` / `S_MTE3` 全流水同步，期间核心完全串行、无任何重叠。对"单个小 tile"的点，这段就是整个内核。
2. **通用转置路径的描述符解码**：每 tile 一次按 rank 的除法/取模。标量除法是 AIV 核上最贵的标量运算，且位于每个 tile 载入之前的关键路径上；外层维大、交换轴小的形状，解码时间可与 DMA 时间相当。
3. **MATRIX_BATCH 覆盖面窄**：每 tile 开销最低的路径被 `tasks ≤ 192 且 ≤ cores×4` 卡住，5–8 tile/核的点落回带逐任务除法的通用 4 槽路径。
4. **split-rows 拷贝的组行数上限**：拷贝路径靠把多行并成一次多块 DataCopyPad 减少 burst 数，`copyGroupRows` 的上限（被 32、轴长、UB/rowPitch 三者取小）就是该家族的 burst 数旋钮。
5. **固定 32×32 转置 tile**：连续轴很长时，tile 数与跨步短 burst 都偏多。

## 5. 专业优化方法

### 5.1 ⚠ P0-1 已证伪：抬高 FAST UB（5,120 B → 16 KiB）不要做

原方向文档曾建议把 `CTD_FAST_UB_BYTES` 从 5,120 B 抬到 16 KiB（再试 32 KiB），预期把每核 chunk 在 5–16 KiB 的拷贝点移到 FAST 路径。**实现并用真实 host 路由代码验证后，该方向不成立：**

- 验证方法：用包内真实 host 路由（`confusion_transpose_d_plan.h` 的 `MakePlan` / `MakeFastPlan` / `MakeBucketPlan`，纯 C++，不需要 CANN）驱动 **12,366 个形状**（rank 1–4，元素 1/2/4/8 B，恒等与交换轴 perm，核数 8/20/40，UB 192/256 KiB），分别编译原版、16 KiB、32 KiB 三种头文件。三种构建均 0 检查失败；host UT / kernel UT 样例（`[2,3,4,5]` fp32）在补丁下逐位不变（FAST，key 6，8 blocks）。
- 结果：**任何核数下都零个形状移到 FAST**；在 20 核与 40 核下补丁**什么都不移动**。全部 136 个发生移动的形状都是 GENERAL → BUCKET，且只出现在核数 = 8 时。32 KiB 与 16 KiB 给出完全相同的 136 个形状。
- 机理（为什么 UB 常量不是约束）：恒等形状在 `MakePlanFromShape` 中塌缩为 rank 1，FAST 的 chunk ≈ 总量/核数 ≤ 32 KiB/8 ≈ 4 KiB，本来就在 5,120 B 以下；真正先绑定的约束是 **FAST 总量上限 32 KiB（`CTD_FAST_MAX_BYTES`）与硬编码的组上限 32**，UB 项 `CTD_FAST_UB_BYTES / rowPitch` 永远轮不到绑定。该常量实际只影响 BUCKET 的 `rowsPerCore`。
- 910B 的 AIV 核数 ≥ 20（公开估计不一：一种刻画为每 die 20 AI 核 / 40 向量核，拆解分析约 25，某论文报告 24），正落在补丁无效果的区间。**结论：不要为 P0-1 花一次 910B 构建/测试。** 补丁 zip 仅保留一种情形：若某次运行暴露 8 个 AIV 核（如 UT 式配置），那 136 个大 pitch 置换拷贝形状会从通用路径移到 BUCKET。
- 真正能拓宽 FAST 的是另外两个约束，但都不能简单抬：`CTD_FAST_MAX_BYTES`（32 KiB）受 FAST 任务以 `uint16_t` 编码 source/target 限制，32,768 元素已是 1 B 类型的安全上限；组上限 32 是 `MakeFastPlan` 中的硬编码。两者都需要更大且单独验证的改动，本轮未做。

### 5.2 P0-2（已实现）：去掉小 tile 的标量转置回退

补丁包 `ConfusionTransposeD_R6S_P0_ScalarFree_910B.zip`，一处一行改动——`code/op_kernel/confusion_transpose_d.h` 的 `RunTask`：

```cpp
// 改前
if ((sizeof(T) == 8 && !t_->gather64) || task.rows * task.cols <= 16) {
    ScalarTranspose(output, input, task.rows, task.cols);
}
// 改后
if (sizeof(T) == 8 && !t_->gather64) {
    ScalarTranspose(output, input, task.rows, task.cols);
}
```

- 效果：≤4 B 类型的 ≤16 元素 tile 改走向量路径（`ReorderTile` → `VectorTranspose`，`TransDataTo5HD`）；8 B 类型无 gather 时保留标量路径——那是它们唯一的路径。
- **可达性（host 侧实测）**：3,708 个转置形状扫描（rank 2–3，1/2/4/8 B，核数 8/20/40）中，1,080 个形状存在 rows·cols ≤ 16 的 tile（在本扫描中均为单槽核心上的单个小 tile）；其中 **270 个在核数 = 20 时由标量改为向量**（1/2/4 B 各 90 个）。8 B 的 90 个保持标量，因为 `gather64` 只在 tile ≥ 128 元素时置位，对这类小 tile 永不置位——与补丁设计一致，P0-2 对 8 B 类型在此无变化。
- **安全性论证**：`VectorTranspose` 本就处理部分 tile（未用 lane 别名到有效行，写出裁剪到 rows × cols）；buffered 路径（`RunBuffered`、`RunFourSlotTranspose`）已经无条件调用 `ReorderTile`，1 行边缘 tile 早就在走这条代码——补丁只是把"两维都小"的 tile 也纳入。`CopyMatrix` 的 `PermuteMatrix` 用的是同一机制。`RunTask` 是 `ScalarTranspose` 的唯一调用者且只在单槽路径上；同步结构不变（向量分支：`MTE2_V` → 重排 → `V_MTE3`）。
- **未验证**：AscendC 内核在本机不编译（无 CANN 头文件），小 tile 向量路径是从既有代码推理的，未在设备实测；无设备计时。收益 confined 于"单个小 tile、≤4 B 类型"的微型转置点——若判题点没有"交换维乘积 ≤ 16"的形状，本补丁测不出任何变化，先核对点位形状再花 910B 运行。

### 5.3 后续方向（未实现）

- **P1-1：通用转置路径的任务地址 host 预计算**。复用 MATRIX_BATCH 的打包思想：当 `taskNum <= 192` 时 host 发出打包任务表（source, target, rows, cols），内核每 tile 只读一个 uint64，消除逐任务除法。用 msprof 看 `aiv_scalar_ratio` 应可测地下降。优先先做 P1-2 的放宽，能复用就不要新开 key 段。
- **P1-2：放宽 MATRIX_BATCH**：tasks 上限 cores×4 → cores×8、总量上限 192 → 384。代价：tiling 结构体涨到约 3 KB（当前 1,560 B，有 `static_assert`），必须确认 CANN 9.1.0 判题 staging 的原始 tiling 容量接受；改动留在现有头文件内，`static_assert` 与 kernel UT 的 tiling 头同步更新（同 LayerNormV3 踩过的 staging 约束）。
- **P1-3：split-rows 拷贝加大 `copyGroupRows`**。仅当 msprof 显示拷贝点 MTE2 受限且 burst 多而短时才动；风险中等——组变大任务数变少，行数少的点可能喂不满核。只对拷贝家族 A/B。
- **P2-1：长连续轴的矩形转置 tile（原型，需新 key）**。连续轴 ≥ 128 且末轴 ≤ 32 时用 32×128 tile：任务数降 4 倍，跨步 load/store 的 burst 长 4 倍。代价是 tile 几何牵动 UB pitch、5HD repeat 设置、8 B 的 Gather 偏移，面很大；先确认判题转置点确有长连续轴再建。
- **P2-2：DENSE（8 B）平面 64 → 256 元素 + 偏移 host 预计算**。单 Gather 设计是对的，但内核侧逐元素 `SetValue` 填 `offsetPairs` 随元素数线性增长，约 256 元素后会吃掉收益，除非偏移移到 host（dense 计划头里已有 host 侧偏移计算可复用）。仅当存在非微型 8 B 点位时相关。

### 5.4 明确不要做的事

- 不要把通用路径槽数抬过 4：流水线以 `i & (depth-1)` 索引槽位且每类事件分配 4 个 event ID，depth 8 需要重构而非改常数。
- 不要"修正"dense 的 key 算术：tiling 中 `keyOffset = CTD_MATRIX_BATCH_KEY_OFFSET` 再加 widthKey 3 得到 19，看起来错、实际正是 key 19 的构成方式，动了会断掉 8 B 路由。
- 不要引入 CANN 9.1.0 AscendC 表面之外的特性（包内现用的 DataCopyPad 扩展参数、TransDataTo5HD、Gather、手工 HardEvent 标志均为 9.1.0 安全）。

## 6. 常见坑与 UT 陷阱

- **"抬常数就能拓宽路径"是最常见的误判**：FAST 的例子表明，常数（UB 预算）可能根本不是绑定约束——先用 host 路由驱动形状扫描确认哪个门限先绑定，再决定改哪里。本包 host 计划是纯 C++，可在无 CANN 环境直接编译驱动，这是验证路由类改动的正确姿势。
- **两份 PATCH-NOTES 互相引用**：P0-1 的 zip 与 P0-2 的 zip 在同一目录，文件名相近，切勿把 FAST_16KiB 的 zip 当成待测补丁提交——待测的是 ScalarFree。
- **UT 样例不经过被改路径**：两个 UT 都用 FAST 拷贝样例（`[2,3,4,5]` fp32），P0-2 改的是单槽转置路径，UT 期望不变、无需改 UT；反过来，UT 通过**不能**证明 P0-2 在设备上正确，必须靠 `-e` 与点位 A/B。
- **8 B 小 tile 永远标量**：`gather64` 的置位条件（tile ≥ 128 元素）意味着任何"让 8 B 小 tile 走 Gather"的想法都先要改置位逻辑，不在本补丁范围。
- **核数假设**：路由对核数敏感（8 核与 20 核结论完全不同）。在 UT 式小核数配置下测到的路由变化，不能外推到 910B。

## 7. 910B 验证清单（CANN 9.1.0）

```bash
source <CANN 9.1.0>/set_env.sh
bash build.sh -j4           # 默认 soc ascend910b
bash build.sh -j4 -u        # 两个 UT 应原样通过（P0-2 无需改 UT）
bash build.sh -j4 -e        # device 0
```

- 测前先按家族分开点位：拷贝 vs 转置、按元素宽度、按每点实际选中的 key（测试期 host 侧记录 key）。跨家族平均会掩盖一切。
- P0-2 的 A/B：≥20 次运行取中位数；仅当微型转置家族提升 >3% 且其他家族回退 ≤3% 时保留；回传每点时延、每点所取 key、以及哪些点存在 ≤16 元素 tile。
- msprof 检查：P0-2 / P1-1 看 `aiv_scalar_ratio`；P1-3 看 `aiv_mte2_ratio` 的 burst 行为；P2-1 看向量流水利用率。
- **不要**为 P0-1（FAST UB 抬高）安排 910B 构建/测试——host 证据已足够否定它（见 5.1）。
