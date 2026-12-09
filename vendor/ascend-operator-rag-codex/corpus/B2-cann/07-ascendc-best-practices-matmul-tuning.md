# Matmul 算子性能调优案例（Ascend C 最佳实践，CANN 社区版 8.1.RC1.alpha001）

- 来源 URL: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1alpha001/devguide/opdevg/ascendcbestP/atlas_ascendc_best_practices_10_0041.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本；索引文本覆盖 double buffer、Iterate 异步接口、L2Cache 切分、核间负载均衡四节及 FlashAttention 案例开头，后续内容见来源页面。

## 使能 double buffer

中

执行于 AI Core 上的指令队列主要包括如下几类：Vector 指令队列（V）、Cube 指令队列（M）、Scalar 指令队列（S）和搬运指令队列（MTE1/MTE2/MTE3）。不同指令队列间的相互独立性和可并行执行特性，是 double buffer 优化机制的基石。

矢量计算前后的 CopyIn、CopyOut 过程使用搬运指令队列（MTE2/MTE3），Compute 过程使用 Vector 指令队列（V），不同指令队列可并行执行，意味着 CopyIn、CopyOut 过程和 Compute 过程是可以并行的。考虑一个完整的数据搬运和计算过程，CopyIn 过程将数据从 Global Memory 搬运到 Local Memory，Vector 计算单元完成 Compute 计算后，经过 CopyOut 过程将计算结果搬回 Global Memory。

在此过程中（未使能 double buffer），数据搬运与 Vector 计算串行执行，Vector 计算单元无可避免存在资源闲置问题，假设 CopyIn、Compute、CopyOut 三阶段分别耗时相同均为 *t*，则 Vector 的利用率仅为 1/3，等待时间过长，Vector 利用率严重不足。

为减少 Vector 等待时间，使能 double buffer 机制将待处理的数据一分为二，比如 Tensor1、Tensor2。当 Vector 单元对 Tensor1 中数据进行 Compute 计算时，Tensor2 数据流可以执行 CopyIn 的过程；而当 Vector 切换到计算 Tensor2 时，Tensor1 数据流可以执行 CopyOut 的过程。由此，数据的进出搬运和 Vector 计算实现并行执行，Vector 闲置问题得以有效缓解。

总体来说，double buffer 是基于 MTE 指令队列与 Vector 指令队列的独立性和可并行性，通过将数据搬运与 Vector 计算并行执行以隐藏大部分的数据搬运时间，并降低 Vector 指令的等待时间，最终提高 Vector 单元的利用效率。通过为队列申请内存时设置内存块的个数为 2，使能 double buffer，实现数据并行，简单代码示例如下：

```cpp
pipe.InitBuffer(inQueueX, 2, 256);
```

**需要注意：**

多数情况下，采用 double buffer 能有效提升 Vector 的利用率，缩减算子执行时间。然而，double buffer 机制缓解 Vector 闲置问题，并不代表它总能带来明显的整体性能提升。例如：

- 当数据搬运时间较短，而 Vector 计算时间显著较长时，由于数据搬运在整个计算过程中的时间占比较低，double buffer 机制带来的性能收益会偏小。
- 当原始数据较小且 Vector 可一次性完成所有数据量的计算时，强行使用 double buffer 会降低 Vector 计算资源的利用率，最终效果可能适得其反。

因此，double buffer 的使用需综合考虑 Vector 算力、数据量大小、搬运与计算时间占比等多种因素。

要点：`InitBuffer` 中使用 2 表示使能 double buffer，占用的物理空间是 `2 * sizeSrc0 * sizeof(half)`，需注意 UB 空间占用翻倍。

## 使能 Iterate 异步接口避免 AIC/AIV 同步依赖

高

在 AIC（AI Cube 核）和 AIV（AI Vector 核）混合编程中，调用 Matmul Iterate 或者 IterateAll 时，AIV 发送消息到 AIC 启动 Matmul 计算。若通过 `Iterate<sync=true>` 同步方式，每次调用都会触发一次消息发送，而通过 `Iterate<sync=false>` 异步方式，仅第一次需要发送消息，后续无需发送消息，从而减少 Cube 与 Vector 核间交互，减少核间通信开销。因此，mix 场景推荐使用 `Iterate<false>` 或者 `IterateAll<false>` 异步接口。

## L2Cache 切分

****：高

****假设，AI 处理器的 L2Cache 大小为 192MB，L2Cache 读写混合带宽约为 7TB/s，而 GM 的带宽约为 1.6TB/s，两者之间存在较大差距。搬入或搬出相同数据量的情况下，访问 L2Cache 读写数据比 GM 更快。若数据无法命中 L2Cache，即需要访问的数据不在 L2Cache 内，导致需要去 GM 上读写，带宽利用效率较低，最终算子搬入或搬出数据变为算子整个运行过程的性能瓶颈。切分策略建议：当输入和输出数据的数据量超过 L2Cache 大小时，Tiling 中使能 L2Cache 切分策略。

假设输入数据大小为 InputTotalSize = 384MB，L2Cache 大小为 192MB，总核数为 20 个核，数据未切分，整体一次完成计算。假设 20 个核一次可以处理共 192MB 的数据，则每个核至少两次读取输入数据。

假设输入数据大小为 InputTotalSize = 384MB，L2Cache 大小为 192MB，能使用的总核数为 20 个核，输入数据均等切分成 2 份数据，则整体分两次进行计算，每次的计算量为 192MB，第一次 20 个核先计算前 192MB 的数据，第二次 20 个核计算后 192MB 的数据。每次计算前读取的数据能够命中 L2Cache，提升算子性能。

## 核间负载均衡

：中

AI 处理器的物理核数是固定的，当 L2Cache 切分之后，可能发生部分核有计算拖尾的情况，即每次所有核计算量除以每个核处理的数据量不能被核数整除，导致最后需要部分尾核来计算尾块数据。而在尾核计算时，部分核始终处于空闲状态，从而使得算子的整体性能变差。

例如，假设总的数据量为 TotalSize，L2Cache 切分之后分为两份 TotalSize/2，每个核每次的计算量为 TotalSize/2/25，即需要 25 个核进行处理，由于 AI 处理器的核数为 20，因此每次计算时，1 到 5 核的每个核需要多算一份数据，导致发生拖尾的情况。针对该切分策略，调整拖尾核的位置后可以达到全局负载最优：完成所有计算时，1 到 10 核多一次数据块的计算，可以实现全局负载最优。

## FlashAttention 算子性能调优案例

#### 案例介绍

本案例中的算子 FlashAttentionScoreGrad，用于训练场景下计算注意力的反向输出，即 FlashAttentionScore 算子的反向计算。

本案例的验证平台为 Atlas A2 训练系列产品/Atlas 800I A2 推理产品，以两个场景为例，第一个场景的输入维度信息为：B=1，N1=12，N2=12，S1=6144，S2=6144，D=128……（索引文本在此处截断，后续调优步骤见来源页面。）
