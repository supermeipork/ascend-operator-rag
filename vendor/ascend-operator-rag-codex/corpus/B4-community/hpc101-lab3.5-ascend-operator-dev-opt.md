# Lab 3.5：昇腾算子开发与优化（HPC101，浙江大学超算队课程实验）

来源平台： HPC101 课程网站（hpc101.zjusct.io，浙江大学超算队）
作者： 负责助教：刘天洋，徐晨，周冠一，胡笠桁，胡哲文
原文 URL: https://hpc101.zjusct.io/lab/Lab3.5-AscendC-Op/
抓取日期： 2026-12-07
来源类型： 社区文章（非官方，结论需自行验证）

> 实验任务：在昇腾 910B4 NPU 上实现一个 `fused_add_rmsnorm` 算子，在保证功能正确的前提下尽可能提高性能。昇腾 NPU 计算资源由华为技术有限公司赞助。

## 实验目的

完成本实验后，应当能够：

- 了解昇腾 910 架构 NPU 的基础架构与计算单元组织；
- 至少掌握 AscendC / TileLang / Triton 中一种程序的基本开发能力；
- 能够比较昇腾 NPU 与 NVIDIA GPU 在设计理念上的异同；
- 掌握华为昇腾 NPU 上常见的算子优化手段，并理解这些手段背后对应着硬件的哪些特性；
- 使用 `msprof` 等工具对算子进行性能分析，并据此定位瓶颈、指导优化方向。

## 背景知识

### FusedAddRmsNorm

`FusedAddRmsNorm` 是把「残差加法（Add）」和「RMSNorm」融合在一起的算子。RMSNorm 对长度为 H 的向量 x 先用均方根做缩放，再乘以可学习权重 w：

RMSNorm(x) = x / sqrt( (1/H)·Σ xᵢ² + ε ) ⊙ w

Transformer 前向中 RMSNorm 之前往往紧跟一个残差加法。`fused_add_rmsnorm` 把两步融合成一个算子，避免残差结果在全局显存中多写一次再读回。融合后的计算为：

- R = x + residual
- rms = sqrt( (1/H)·Σ Rᵢ² + ε )
- y = (R / rms) ⊙ w

算子同时输出 `residual_out`（= R，供后续残差流继续使用）与 `y`（归一化输出）。

### 昇腾 910 NPU 与达芬奇架构

达芬奇架构采用 **Cube + Vector + Scalar** 三种计算单元的异构组合：

- **Cube 单元**：承担矩阵乘法（GEMM）类运算，一个周期可完成一次 M×K×N 的矩阵乘，类似 CPU 上的 AMX / SME 扩展；
- **Vector 单元**：承担向量与元素级运算（Cast、Add、Mul、Reduce、Sqrt 等），类似 CPU 上的 AVX / SVE 向量化扩展，但宽度较宽（一次处理 256B）；
- **Scalar 单元**：承担标量运算、地址计算与控制流。

Cube + Vector + Scalar 三个物理单元在一个 AI Core 内部并行执行，配合多级片上存储（UB / L1 / L0A / L0B / L0C）完成计算。多个 AI Core 组成一颗 NPU，通过 HBM 全局显存共享数据。

#### AI Core 与 AIC / AIV 分离架构

在 910B 系列上，AI Core 采用了 AIC / AIV 分离的设计：

- **AIC（AI Cube）**：内置 Cube 单元、L1、L0A/L0B/L0C 等存储，主要承担矩阵乘类指令；
- **AIV（AI Vector）**：内置 Vector 单元、UB（Unified Buffer）等存储，主要承担向量与元素级指令；
- AIC 与 AIV 在物理上分离，通过片内总线通信；它们之间以及 AI Core 之间通过全局显存（GM / HBM）协作。

（另有耦合架构：可直接在 AIV 的 UB 与 AIC 的 L1 / L0C 之间搬运数据而不需要经过全局内存，常见于边缘推理系列如昇腾 310B。）

#### AIV 内部结构（Ascend 910B4）

| 资源 | 容量/规格 | 用途 |
| --- | --- | --- |
| **UB（Unified Buffer）** | 192 KiB / AIV | 向量计算的快速访存区，所有 Vector 指令的操作数必须在 UB 上 |
| **Vector 单元** | 256B (VLEN) | 执行 Cast/Add/Mul/Reduce 等向量指令 |
| **MTE2 搬运单元** | — | GM → UB 的数据搬入 |
| **MTE3 搬运单元** | — | UB → GM 的数据搬出 |
| **Scalar 单元（S）** | — | 标量运算、地址计算、控制流 |

#### 数据搬运与流水、同步机制

AIV 上有 MTE2（GM→UB）、V（Vector 计算）、MTE3（UB→GM）三条独立的流水线。两种同步机制：

1. **`TQue` 队列语义自动同步**：用 `inQueX.AllocTensor` → `DataCopy` → `inQueX.EnQue` 发射搬入指令后，再 `inQueX.DeQue` 取出给 Vector 用时，`EnQue` / `DeQue` 内部会自动插入 MTE2→V 的同步事件——不需要手动 `SetFlag/WaitFlag<HardEvent::MTE2_V>`。同理输出端 `outQueY.EnQue` → `outQueY.DeQue` 自动处理 V→MTE3 的同步。
2. **`PipeBarrier<PIPE_*>` 显式屏障**：保证某一条流水线内部的同步关系，常用 `PIPE_V`。Ascend NPU 的 V 流水线被设计为直接操作内存，**不保证 V 流水线内部的 RAW 依赖能够被自动、正确地处理**。开发者需要在存在 RAW 依赖的指令之间显式调用 PipeBarrier()，确保本核此前发出的所有 V 指令均已执行完成。

为减少手动插屏障的负担，bisheng 编译器提供 `--cce-auto-sync` 选项：启用后编译器会根据可见的 LocalTensor 读写依赖自动插入必要的屏障。但当代码中涉及指针运算、容器传递或手工地址操作时，编译器的依赖分析可能失效，此时需要手动插入屏障。

### 算子开发路径

实验框架支持 Ascend C、TileLang 和 Triton 三种路径。Ascend C 更接近昇腾硬件，开发者需要显式处理数据切分、片上存储、数据搬运和计算流水；TileLang 与 Triton 提供更高层的 DSL 编程模型，由编译器承担更多底层实现，但在某些细节上对硬件的控制力可能弱于原生路径。

一个完整的 Ascend C 自定义算子通常由三部分组成：

- **算子原型（Op 定义）**：声明输入、输出与属性，注册 shape/dtype 推导函数与 tiling 函数。OpDef 类与注册宏等骨架可由 CANN 的 `msopgen` 工具从算子信息 JSON 自动生成，但 tiling 函数中的切分逻辑仍需开发者手写；
- **Host 侧 tiling**：根据输入 shape、数据类型和平台信息计算切分参数，决定每个核处理多少数据、UB 如何分配，并把 tiling 数据传给 kernel（类比 CUDA 中设置 grid/block 并准备 kernel 参数，但额外承担了数据分区与 UB 规划）；
- **Kernel 实现**：在 AI Core 上执行真正的计算，负责 GM↔UB 搬运、UB 内计算、结果写回。

## 性能分析 Profiling

对标 NVIDIA 的 Nsight System / Nsight Compute，华为提供 MindStudio 一族工具，命令行主要体现为 `msprof`，图形化版为 MindStudio Insight。

### `msprof op`：分析算子的宏观特点

对目标算子进行板端采集。结果集中在宏观指标：算子运行时间、NPU 上各个单元（如 Vector）的利用率、UB 等不同层级缓存间的带宽、L2 Cache 命中率、不同 AI Core 任务量是否均匀等。

```bash
# 采集默认的计算、访存、流水线和资源冲突指标
msprof op \
    --kernel-name="fused_add_rms_norm" \
    --launch-count=1 \
    --aic-metrics=Default \
    --output=./op_prof \
    python3 checker/test_op.py 2
```

生成目录中的 `visualize_data.bin` 可导入 MindStudio Insight 查看图形化结果。分析时可检查：

- `Block Dim` 与各核工作量是否符合 tiling 设计，是否存在空闲核、明显拖尾或负载不均匀；
- Vector 等运算单元的利用率是否较高；
- UB 高速缓存的利用带宽是否够高，次一级的 L2 Cache 命中率是否足够。

注意：利用率表示该运算单元处于活跃状态的比例，不一定等同于"有效工作"的比例。多条流水线可以重叠，不同单元之间的利用率没有明显关系；单个指标较高或较低也不足以单独证明瓶颈。

### `msprof op simulator`：观察指令流水与同步

Simulator 在 CPU 上模拟指定 SoC 的指令执行，适合检查指令发射顺序、流水线空泡、`SetFlag/WaitFlag` 等同步事件和资源冲突，生成流水图（Timeline）。

```bash
msprof op simulator \
    --soc-version=Ascend910B4 \
    --kernel-name="fused_add_rms_norm" \
    --launch-count=1 \
    --output=./op_sim \
    python3 checker/test_op.py 2
```

它不是真实 NPU 计时工具：仿真耗时不能与 `Task Duration(us)` 比较，缓存、带宽竞争和运行时调度应以板端结果为准。由于是 CPU 模拟、性能很差，模拟时应设置较小的数据规模。

### 从现象提出可验证的假设

Profiler 给出的是证据，而不是自动生成的优化结论。按"现象—假设—实验"推进：

| 观测现象 | 可优先检查 | 下一步实验 |
| --- | --- | --- |
| MTE2/MTE3 时间较长，Vector 经常等待 | 搬运粒度过小、重复读写 GM、未形成流水 | 合并搬运或复用 UB 数据，通过流水开启双缓冲技术 |
| Vector 流水长时间连续工作 | 指令数量、规约层数、类型转换或高代价指令 | 优化计算逻辑，实现更高性能的同样计算功能 |
| 各流水线都存在大段空泡 | 过宽的屏障、Scalar 依赖、tile 太少 | 用 simulator 对齐空泡与同步事件，再收窄同步范围 |
| 部分核明显更早结束 | 多核切分不均或尾块集中 | 调整 Tiling 和 NPU 侧 Init 时的工作分配 |
| Roofline 接近带宽上限 | 算子可能受 GM 带宽约束 | 优先减少 GM 往返，而不是继续增加 Vector 指令并行度 |

每次只改变一个主要因素，先跑完整正确性测试，再重复计时。只有当对应指标与端到端耗时同时朝预期方向变化时，才能较有把握地解释优化收益。

## Ascend C 简介（核心概念）

### Tensor 编程模型

- **UB 与 LocalTensor**：Vector 指令的操作数必须位于 AIV 内的 UB 上。Ascend C 以 `LocalTensor<T>` 表示一段 UB 上的逻辑数据视图，承载数据类型 `T`（如 `half`、`float`）与长度信息，本身不直接分配内存，需从 `TBuf` 或 `TQue` 中获取。`GlobalTensor<T>` 是 GM 上的对应视图，用于 `DataCopy` 等搬运 API 的源/目的。Ascend C 也提供单个数据的 API（`GetValue` / `SetValue`），但性能通常比较糟糕。
- **TPosition**：标识缓冲区在存储层级中的物理位置：
  - `VECIN`：与 MTE2 流水衔接的输入侧 UB，通常作为搬入队列位置；
  - `VECOUT`：与 MTE3 流水衔接的输出侧 UB，通常作为搬出队列位置；
  - `VECCALC`：纯 Vector 侧的 UB，不参与 `TQue` 的跨流水线同步，常用于常驻或中转数据。
- **TBuf**：`TBuf<TPosition>` 是 UB 上的静态缓冲区，由 `TPipe::InitBuffer` 在 kernel 启动前按字节大小分配，生命周期与 kernel 一致。它直接持有 `LocalTensor`，不参与任何同步事件的插入，适合存放常驻数据（如 weight）或临时中转缓冲（如平方缓冲、规约暂存）。
- **TQue 与流水**：`TQue<TPosition, BUFFER_NUM>` 在 `TBuf` 之上提供队列语义，用 `AllocTensor → EnQue → DeQue → FreeTensor` 描述一段 LocalTensor 在流水阶段间的所有权与同步事件转移。`BUFFER_NUM` 控制队列深度，设为 2 即为相邻 tile 的搬入与计算提供交叠空间。

### 内存搬运类 API

- `DataCopy`：用于 GM↔UB 间对齐、连续或规则分段的数据搬运；
- `DataCopyPad`：进一步支持非 32B 对齐的尾块，可通过 `isPad`、`leftPadding`/`rightPadding`、`paddingValue` 控制尾部填充值，避免越界读写或破坏对齐。`DataCopyExtParams` 以 `blockCount` / `blockLen` / `srcStride` / `dstStride` 描述多段搬运的几何。

### Vector 计算 API

元素级运算包括 `Cast`（类型转换，可指定 `RoundMode`）、`Add`、`Mul`、`Div`、`Sqrt`、`Rsqrt` 等，通常以 `dst, src0, src1, maskCount` 形式调用；`Duplicate<T>` 用标量广播填充一段 LocalTensor。所有调用都按 32B 对齐（FP16 16 元素、FP32 8 元素）操作，非对齐尾数由 mask 或 `DataCopyPad` 处理。

沿一维规约的指令以 `Reduce<op>` 为主（求和、取极值等）。Ascend C 同时提供更底层的 `BlockReduce<op>` 与 `WholeReduce<op>`，用来减小 `Reduce<op>` 的开销。

## 编写高性能的 Ascend C 算子

> 以下给出的是可能有效的优化方向，而不是必须实现的。请始终以性能结果和 profiling 结果为准。

### 让搬运与计算形成流水

AIV 的 MTE2、Vector 和 MTE3 可以分别执行搬入、计算和搬出，三者相互独立，同一时间重叠不同单元的执行可大幅掩盖时间。Ascend C 倡导把一个 tile 的处理拆成 `CopyIn → Compute → CopyOut` 三段式，明确生产者和消费者关系，并用 `TQue` 在阶段间传递 LocalTensor 的所有权与同步事件，这样能让编译器识别依赖关系并**自动**开启流水。

将队列的 buffer 数设为 2（或更多），可以为相邻 tile 交叠提供空间：当一份数据参与 Vector 计算时，另一份数据才有机会同时搬入或搬出。这就是 Double Buffering 技术。注意：Double Buffer 并不总是保证自动加速，其是否生效还需要满足相邻阶段之间没有不必要的全局同步等条件。

### 让中间结果留在 UB

融合算子的主要价值，是让前一阶段的输出直接成为后一阶段的 UB 输入，而不是每经过一步就写回 GM。官方示例中的反例执行两次 GM 往返，正例则在 `VECCALC` 中保留中间值。

对 FusedAddRmsNorm 而言，R = x + residual 随后还要用于输出 `residual_out`、平方和规约以及计算 y。只要 UB 容量允许，就应保留可复用的 R，并把写回 `residual_out` 的副本交给输出队列，避免为后续计算再次读取 GM。`weight` 在所有行上相同，也可以按核或按 tile 复用。与此同时，应统计所有常驻 buffer 与双缓冲队列的总占用，避免为了复用而挤压 tile 大小或导致 UB 超限。

### 根据 shape 设计 Tiling

多核和单核 tiling 需要一起设计：

- 运行时通过平台接口查询 AIV 核数与 UB 容量，不把某个环境中的数值写死到策略中；
- 各行相互独立时，优先沿独立维（如 B）切分。使用商和余数分配大小核，使各核行数最多相差 1，避免简单向上取整造成尾部空闲核；
- 当独立维很小时，盲目启动全部 AIV 没有收益。沿其他维（如 H）切分虽然能增加并行度，却会引入跨核规约或额外 pass，需要根据实测决定是否值得；
- tile 大小既要满足 UB 预算，也要让每核有足够多的 tile 支撑流水。最大的 tile 不一定最快，最小的 tile 也会增加循环和搬运启动开销。

**从启动开销的角度思考为什么不一定需要启动全部 AIV**：每个核被启动时都要单独付一次初始化开销（加载配置、建立执行上下文、准备片上资源等），这部分几乎无法通过流水、搬运或规约优化消除——只和"启动了多少个核"有关。用一个 body 几乎为空的算子、只改变 `<<<blocks>>>` 下发 AIV 数目、用 `msprof op` 测得的 Task Duration 可近似认为是启动开销：它随启动核数近似线性增长（约 2 核 0.67 µs → 40 核 2.25 µs），本身处在微秒量级，在大算子里几乎被 profiling 波动淹没；但当算子整体只有几微秒、单核计算量又很小时就占比可观。因此计算量过小的任务要选择"够用就好"的核数，而不是无脑写满全部 AIV。

公开评测 shape 中既有 B=1，也有 H 非 32B 对齐的情况。一个只对 [256,1024] 快、但在小 B 或尾块上出错的 tiling 不是有效实现。

### 提高搬运效率

MTE 搬运存在固定启动成本，单次搬运过小时难以充分利用带宽（昇腾社区对不同搬运量的带宽利用率测试表明，小数据搬运不能很好地利用带宽；相关结果不一定适用于 910B4，只表明趋势）。

若 UB 预算和数据布局允许，可以尝试用一次 `DataCopy` 搬运多行，或用 `blockCount`、`blockLen` 与 stride 参数表达规则的多段搬运，减少逐行发射指令的开销。同时注意：

- GM 起始地址、每行 stride 和 UB 地址的对齐会共同影响搬运效率；
- 非对齐尾块应使用 `DataCopyPad` 或等价 mask 正确处理，不能为了对齐越界读写；
- 合并搬运会增加 UB 占用，并可能减少每核 tile 数，应与 Double Buffer 一起重新评估。

### 选择合适的规约实现与精度

高效的归约操作是这个算子获得高性能的关键一环。Ascend C 提供的 `Reduce<op>` 类算子可能存在较多的同步 Flag 设置和边界检测，实际上可能并不能获得很好的性能。因此 Ascend C 同时提供了更底层的 `BlockReduce<op>` 和 `WholeReduce<op>` 操作。两者在单次执行速度和吞吐效率上各有优劣，合作起来可能获得比原生 `Reduce<op>` 更好的规约性能和运算单元利用率。

同时，本实验的输入输出是 FP16，但这并不意味着平方和也适合在 FP16 中累加。使用 FP32 作为中间结果通常更稳健，但会占用更多 UB，也可能增加 Cast 和 Vector 计算开销。可以尝试减少重复 Cast、缩短 FP32 数据的存活范围。任何低精度或近似方案都必须通过最后的精度校验。

**拓展阅读（昇腾社区官方技巧系列，原文列出）**：Ascend C 算子性能优化实用技巧 01：流水优化；02：内存优化；03：搬运优化；04：Tiling 优化；05：API 使用优化。

## 实验任务与评测要点（摘要）

- 接口：`fused_add_rmsnorm(x, residual, weight, eps)`，eps 默认 1e-6；输入 x/residual/weight 为 [B,H]、[B,H]、[H] 的 FP16；输出 y 与 residual_out 均为 [B,H] FP16。本实验采用非原地接口，x 和 residual 为只读输入。
- `enable_pdl` 属性：在昇腾 NPU 上不存在对等的硬件机制（PDL 是 CUDA 12.3+ 的 Programmatic Dependent Launch），该属性不产生任何实际效果，不应期望通过它获得性能收益。
- 正确性 case 覆盖：32×4096（小规模、对齐）、256×1024（性能评测配置）、1×4096（单行）、1997×3037（行数与尾部均不对齐）、2048×4096（大规模、对齐）；正式评测还有隐藏 case，不能只针对公开配置硬编码。Golden 在 FP32 下完成全部计算后转 FP16；逐元素通过条件为 |o−g| ≤ 1e-3 或相对误差 ≤ 1e-3，错误元素比例要求为 0。
- 性能评测：shape [256,1024]、FP16、eps=1e-6，指标为 `msprof op` 的 Task Duration(us)（热身 10 次）。
- Ascend C baseline 的组织：Host 侧读取 shape 和属性生成 tiling；Device 侧按行分配工作，FP16 数据进入 UB 后主要使用 FP32 计算，再转换为 FP16 输出；已展示 TQue、TBuf、数据搬运、Vector 计算和规约的基本组织，但同步、流水和 tiling 仍有优化空间。
