# Ascend 910B4 硬件架构与极限算子优化基线

```yaml
hardware:
  vendor: Huawei
  architecture: DaVinci
  soc_version: Ascend910B4
  soc_family: Ascend910B
software:
  cann_version: "9.1.0"
  compiler: BiSheng
  language: AscendC
topic:
  - hardware_architecture
  - roofline
  - memory_hierarchy
  - vector_pipeline
  - data_movement
  - bank_conflict
```

## 1. 核心硬件参数（Ascend 910B4）

- **计算单元（分离架构）**：20 AIC (Cube) + 40 AIV (Vector)，纯 Vector 算子最大并发核数 `blockDim = 40`（1:2 核配比；CV 融合场景按 AIC 20 核联动 40 AIV）。
- **片上存储层次**：
  - **UB (Unified Buffer)**：每个 AIV 约 **192 KB**（`196,608 B`），Vector 指令操作数必须驻留 UB。
  - **L1 Buffer**：每个 AIC 约 **512 KB**，L0A / L0B 各 64 KB，L0C 128 KB。
  - **GM (HBM)**：带宽是绝大多数 Vector / Elementwise / Reduction / Transpose / PadGrad 算子的第一瓶颈。
- **对齐与搬运硬约束**：
  - UB 访存基本对齐粒度：**32 Byte**（1 个 block = 16 个 FP16 或 8 个 FP32）。
  - 单次连续 `DataCopy` 达到 **256B 对齐** 且单次搬运量 **≥ 16 KB** 时，MTE2/MTE3 才能逼近 HBM 有效带宽上限；小碎块搬运会严重受限于突发传输效率与调度延迟。
  - `DataCopyPad` 支持非 32B 对齐搬运，但需注意 `DataCopyExtParams` 的 `stride` 语义是 **gap（块尾到下一块头）**，而非步长 advance；滥用 `DataCopyPad` 代替对齐 `DataCopy` 会损失带宽。
- **Vector 指令宽度与 Repeat**：
  - 单次 Vector 指令处理 256 Byte（8 个 32B block = 128 个 FP16 或 64 个 FP32），最大 `repeatTimes = 255`。
  - 尽量用连续大块配合最大 repeat，减少 Scalar 发射循环次数。
- **Bank Conflict**：
  - UB 按 32 个 Bank、每个 Bank 32B 交织；当同一条 Vector 指令的 src0/src1/dst 落在相同 Bank 组或跨步访问命中同 Bank 时触发冲突，导致 `vec_ratio` 虚高而有效吞吐骤降。通过调整缓冲区起始偏移（padding 1~2 个 32B block）可消除。

## 2. 910B4 极限优化（50-Case 特化）关键原则

1. **Roofline 先行**：
   - 计算理论下界 $T_{\min} = \max\left(\frac{\text{ReadBytes}+\text{WriteBytes}}{B_{\text{eff}}},\ \frac{\text{FLOPs}}{P_{\text{peak}}},\ T_{\text{launch}}\right)$。
   - 达成率 > 85% 的 Memory-bound case 收益递减，应立即把迭代算力转向达成率 < 60% 的瓶颈 case。
2. **流水线并行（MTE2 / Vector / MTE3 重叠）**：
   - 使用 Double Buffer（`BUFFER_NUM = 2`）甚至 4-Buffer 掩盖 HBM 延迟；若 `TQue` 同步开销过高，对极小/高频循环可下沉到 `SetFlag/WaitFlag` + `PipeBarrier` 精准手动流水。
3. **消除 Scalar 瓶颈**：
   - 50 个测评点已知时，把 `shape`、`stride`、`tile_size`、`loop_count` 编译期模板化，干掉整数除法/取模和运行时分支判断。
   - 对小 Shape 点，消除 Host Tiling 动态计算与多余 `InitOutput` / workspace 清零，使用静态预计算 Tiling 查表。
4. **多核负载均衡**：
   - 检查 40 个 AIV 的 `min / avg / max` 耗时，避免最后几个尾块只落在 1~2 个核上形成严重长尾。
