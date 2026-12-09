# 第六题 PadV3Grad（CANN 9.1.0 / Ascend 910B）

> 验证状态总览：本文结论来自代码走读、包自带 portable 替身 harness 的 CPU 验证（670/670）与拍级 bank 模拟；**没有任何一条是 910B 真机计时**。判题成绩只有作者自验证报告里的 v1 数据（点 1–4：12.16 / 7.81 / 13.04 / 12.46 µs，TBest 5.02 / 5.12 / 4.88 / 4.98 µs）。

## 1. 算子定义与数学语义

PadV3Grad 是前向 PadV3 的反向算子。前向把原张量按每维的填充量（paddings）扩边得到 padded 张量；反向输入是 padded 形状上的梯度 `x`，输出是原张量形状上的梯度 `y`。

- 输入：`x`（padded 形状的梯度，fp16 / fp32）、`paddings`（每维左右填充量，普通输入张量，由 kernel 在 device 侧直接读取）、输出 `y`（原形状）。
- 语义（与内置 TBE PadV3Grad、`samples/reference.py` 一致）：对每个输出下标 `i`，

$$y[i] = \sum \{\, x[o] : \mathrm{map}(o) = i \,\}$$

其中 `map` 按维度可分离：每一维上，填充后位置 `o` 落在 front / 内部 / back 三段，分别按模式映射回 `i`：

- 内部段：恒等映射；
- front / back 段：按填充模式做镜像映射（`reflect` / `symmetric` / `circular`）或边界折叠（`edge` / `replicate` 类，边界下标对应一段连续区间）；`constant` 模式下填充区不回流。

关键性质：这是**多对一折叠求和**（与 StridedSliceGrad 的一对一散射拷贝相反），但每个输出元素只由唯一一个核写入——单趟、无 atomic、无跨核同步。fp16 输入时累加在 fp32 中进行（`accumulatorBuf` 为 float），最后舍回。

## 2. 参考实现与边界情况

- 参考实现：`samples/reference.py`，语义对齐内置 TBE PadV3Grad；判题 golden 以它为准。
- 每一维的来源结构：对某个输出下标，该维的输入位置来源最多是**两组等差数列**（`DimSources`，每组 `o = start + k * step`），edge 模式下边界下标对应一段连续区间（区间求和）。
- 最后一维的前向分段：period block（周期镜像块）/ 恒等 / 边界折叠三类；升序片段用向量 `Add`，镜像（降序）片段读入后**标量反序**写回（镜像数据量与填充量成正比），edge 边界折叠用 `SumRun` 区间求和。
- 已知历史问题：v1 的判题点 5 报错 `ACL error 507035`——这是 v1 既有问题，与 bank 补丁无关，补丁不预期修复它。

## 3. 实现结构

### 3.1 Host tiling

- tiling 给出 rank、形状/步长相关的静态量；**paddings 的值与 in/out shape、stride、leftPad/rightPad 全部由 kernel 在 device 侧现场计算**（`ReadPaddingsFromDevice` + `ComputeShapes`），host 不依赖输入数据值。
- 真机上 `ubFactor` 恒为 8192（tiling 公式在 192KB UB 下顶格），故 fp32 时 `accBytes = ubFactor × 4 = 32768 B`。

### 3.2 Kernel 数据流

每个核负责输出的一段连续区间，区间按「行」（最后一维）切成 tile：

1. 对一个输出行，枚举外层各维对应该下标的输入位置组合（`BuildDimSources`），得到若干个 x 行基址；
2. 对每个行基址，`AddLastDim` 按最后一维分段把 x 片段累加进 UB 中的输出 tile：升序片段走 `LoadChunk`（`DataCopyPad` 整段搬入 `loadBuf`）→ `AddRun`（fp32 直接 `Add`；fp16 先 `Cast` 到 `castBuf` 再 `Add` 到 `accumulatorBuf`）；镜像片段标量反序；edge 折叠走 `SumRun`；
3. tile 累加完成后 `StoreTile` 一次性写回 GM（fp16 时先 `Cast` + `CAST_RINT`）。

UB 三缓冲（fp32 基址）：`accumulatorBuf` = 0、`castBuf` = 32768、`loadBuf` = 65536。`ClearAccumulator` 用 `Duplicate` 清零。

### 3.3 访问点清单（bank 分析的事实基础）

| 位置 | 指令 | 访问形态 |
| --- | --- | --- |
| `AddRun`（fp32） | `Add(acc, acc, load, count)` | 双源单位步长，acc 原地 |
| `AddRun`（fp16） | `Cast(cast, load)` + `Add(acc, acc, cast, count)` | 单位步长 |
| `ClearAccumulator` | `Duplicate(acc, 0, count)` | 单流写，单位步长 |
| `StoreTile`（fp16） | `Cast(load, acc, CAST_RINT)` | 单位步长 |
| `LoadChunk` | `DataCopyPad(load, GM, blockCount=1)` | 单位步长突发，DMA 不经向量口 bank 模型 |
| 镜像段 / `SumRun` / `AddRegion` 折叠 | 标量 `GetValue/SetValue` 循环 | 标量口，与向量 bank 无关 |
| `AddRun` 不对齐分支 | `accOffset % 8 != 0` 时退标量 | 32B 对齐问题，不是 bank 问题 |

## 4. 性能瓶颈分析

**结论：本 kernel 不存在经典 bank conflict 点，真正的瓶颈是 `AddRun` 的串行结构。**

1. **没有带步长的向量访问**：全部向量指令（`Add`、`Cast`、`Duplicate`）都是单位步长，`DataCopyPad` 是整段搬运，镜像段是标量循环。bank conflict 的经典触发条件是「一条向量指令内部带步长访问」（读矩阵列、转置读等），这里一条都没有。**这解释了为什么曾经有一次 padding 改动改完没有收益**——没有可修的点，且改数据排布的 padding 会动到分块与 DMA 形态，反而可能变慢。
2. **Span 式串行（第一瓶颈）**：每次 `AddRun` 调用被**两对硬同步**夹住（`V_MTE2` → DMA → `MTE2_V` → 向量计算），且装载缓冲只有一个槽——DMA 延迟全程裸露，没有任何重叠。判题点 1–4 的输出只有几十个元素量级，每行要枚举多个片段，每个片段一次 `AddRun` = 两对同步 + 一条小 DMA，**固定开销主导**。
3. **跨流缓冲同余（唯一站得住的 bank 嫌疑，量级存疑）**：acc / cast / load 三缓冲基址差（32768 / 65536 B）恰好是 512B / 1024B / 1536B 三种候选 bank 周期的整倍数。拍级模拟（`bank_sim.py`，一拍 256B = 8 个 32B 块）结果：

| 模型（周期） | 现状 | +32B | **+256B** | +512B |
| --- | --- | --- | --- | --- |
| 32 bank 教学模型（1024B） | 2（最坏） | 2 | **1** | 1 |
| 16 bank 组 / 2201 文档（512B） | 2（最坏） | 2 | **1** | 2 |
| 48 bank（1536B） | 1 | 1 | **1** | 2 |

（数值 = 同一拍内两条源流落到同一 bank/组的最大重数，2 = 有冲突，1 = 完全错开。）注意：每次 `Add` 的数据量是片段级、向量拍数占比低，即使同余机制真实存在，预期收益也小；与 TBest 的差距（7.8–13.0 µs vs 4.9–5.1 µs）主要不在这里。

## 5. 专业优化方法

### 5.1 +256B 缓冲错位补丁（已交付，待真机 A/B）

只改 `Init` 的缓冲分配，不动数据排布、不动 tiling、不动同步：

```cpp
const int64_t bankShift = accBytes >= 1024 ? 256 : 0;
pipe.InitBuffer(accumulatorBuf, static_cast<uint32_t>(accBytes + bankShift));
pipe.InitBuffer(castBuf,        static_cast<uint32_t>(accBytes + bankShift));
pipe.InitBuffer(loadBuf,        static_cast<uint32_t>(loadBytes));
```

- 效果：cast 基址 32768 → 33024，load 基址 65536 → 66048（fp32），任意两流基址差都变成「周期 + 256B」，在 16 组 / 32 / 48 bank 三种模型下都完全错开。+256B 是三种模型下同时错开的**最小**错位；**+32B 已被模拟证明无效**（窗口仍重叠 6/8），+512B 在两个模型下绕回重叠，不要用。
- 代价：512B UB（192KB 的 0.26%）；`accBytes < 1024` 的小 UB 测试配置自动关闭错位。
- 风险：最坏情况是「无收益」，不会像改排布的 padding 那样变慢；收益必须按第 7 节协议在真机量出来再下结论。
- 验证状态：包自带 portable harness（直接编译生产 kernel）普通模式与严格 32B 对齐模式各 **670/670 PASS（CPU 验证）**，最大绝对误差 0.000732，分核直方图与未改版本逐项相同。

### 5.2 下一轮的第一杠杆：合入作者 v2 的结构（未实施）

作者自验证报告 §8 的 v2 指令计数（9 个代表用例合计）：DMA 读 1087 → 135、事件同步 9342 → 1256、DMA 写 343 → 50。**v2 不在已交付的 `code/` 里**——当前代码没有小 shape 常驻路径，也没有行块批量搬运。建议顺序：

1. 先合入**小 shape 常驻路径**：输出 ≤ 64 元素时，整 x 一次 DMA 进 UB、UB 内累加、一次写回；
2. 再考虑**装载缓冲双槽化**，让 DMA 与向量计算重叠，拆掉 `AddRun` 两侧的硬同步对。

每一步都用同一套 A/B 协议单独验收。

### 5.3 明确不要做的事

- 不要再对本 kernel 做「改数据排布」式 padding：无带步长访问点，改排布只会扰动分块与 DMA 形态。
- 不要把补丁与任何其他改动同批提交：一次只验一个变量，否则结果无法判读（上次 padding 实验无法判读的原因之一）。

## 6. 常见坑与 UT 陷阱

- **把「没收益的 padding」误判为姿势不对**：先做访问点清单——没有带步长向量访问，就没有经典 bank conflict 可修。
- **+32B 小错位是无效操作**：拍级模拟下任何模型重数都不变；错位量必须按「一个向量拍宽 = 256B」量级取。
- **bank 模型本身不确定**：公开资料只能把真实映射缩到 16 组 / 32 / 48 bank 三个候选模型，「有没有冲突」取决于真实映射细节——这正是必须真机 A/B、不能靠模拟下结论的原因。
- `AddRun` 的不对齐分支（`accOffset % 8 != 0` 退标量）是 32B 对齐问题，不要与 bank 问题混为一谈。
- 判题点 5 的 `ACL error 507035` 是 v1 既有错误，不要归因到新补丁上；A/B 时单独记录点 5 状态。

## 7. 910B 验证清单

环境：CANN 9.1.0、Ascend 910B，`source set_env.sh` 后进入 `code/`。

1. **先验未打补丁的基线**：`bash build.sh -j4`（成功标志：`build/op_kernel/ascendc_kernels/binary/ascend910b/` 下有 kernel `.o`，且有非空 `build/custom_opp_*.run`）→ `bash build.sh -j4 -u`（带 `NLOHMANN_JSON_INCLUDE_DIR` / `GTEST_SOURCE_DIR`）→ `DEVICE_ID=0 bash build.sh -j4 -e` 对 `samples/reference.py` 干净 PASS。
2. **打补丁**：用补丁版 `pad_v3_grad.h` 覆盖 `code/op_kernel/pad_v3_grad.h`（网页提交用同内容的 `.txt` 副本）；`build.sh` 会按源码指纹自动清 `build/` 重编。
3. **重复第 1 步的 build / -u / -e**：两版必须通过同样的正确性门、输出一致；任何差异都是回归，先停下保留日志，不要进入计时。
4. **计时 A/B（二选一）**：
   - 方案 A（首选）：基线版与补丁版分别单独提交 CANNJudge（一次只差这一个变量），对比点 1–4 与基线 12.16 / 7.81 / 13.04 / 12.46 µs；
   - 方案 B（本地）：同一台 910B、同一环境，每点跑 **≥ 20 次取中位数**（不比单次最优），每版留一份 msprof 看 vector 流水占比。
5. **判定带**：中位数提升 > 3% 且 msprof 向量侧同步变好 → 补丁成立，保留；变化在 ±3% 内 → 判定无收益，**回退补丁**，结论记为「跨流同余机制在本 kernel 不成立或占比可忽略」，转第 5.2 节的串行结构改造；变差 > 3% → 立即回退并保留 msprof（与模拟预测矛盾，说明映射模型还有未考虑因素）。
