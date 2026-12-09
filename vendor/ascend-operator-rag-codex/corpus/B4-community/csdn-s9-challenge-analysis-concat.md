# 昇腾AI算子挑战赛S9赛题分析

来源平台： CSDN
作者： ruiqideng
原文 URL: https://blog.csdn.net/ruiqideng/article/details/163351391
抓取日期： 2026-12-07
来源类型： 社区文章（非官方，结论需自行验证）

> 抓取说明：本文深入分析昇腾AI算子挑战赛S9的五个核心赛题：Concat、Greater、IndexAdd、Transpose 和 SquareSumV1。本次抓取到的正文包含总览与 Concat 一题的完整分析（功能、瓶颈、优化难点、Tiling Key 设计），其余赛题的逐题章节未能完整抓取，未作补写。

## 总览：五道赛题覆盖的五种核心能力

| 赛题 | 内核类别 | 主要瓶颈 | 功能难度 | 极致优化难度 |
| --- | --- | --- | --- | --- |
| Concat | 多输入数据搬运 | GM 带宽、碎片化搬运 | 低 | 中高 |
| Greater | Elementwise + Broadcast | 带宽、广播寻址、启动开销 | 低 | 中 |
| IndexAdd | Scatter + Reduce | 随机写、冲突、原子累加 | 高 | 极高 |
| Transpose | Layout Transform | 非连续访存、地址重排 | 中 | 高 |
| SquareSumV1 | Map + Reduce | 归约、同步、精度 | 中 | 高 |

作者判断：厂商希望通过这五题覆盖 Ascend C 算子开发最核心的五种能力：**连续搬运、广播矢量计算、非规则 Scatter、数据布局转换、并行归约**。它们组合起来，基本就是后续开发大模型融合算子的基础积木。

---

## 一、Concat

### 1. 功能

Concat 将一组张量沿指定维度拼接。例如：

```
a.shape = [2, 3]
b.shape = [2, 4]
out = torch.cat([a, b], dim=1)
out.shape == [2, 7]
```

除拼接维度外，其余维度必须相等。PyTorch 将 `cat` 视为 `split`、`chunk` 一类操作的逆过程。

将张量统一表示为 `[outer, concat_dim, inner]`。若有多个输入：

```
input0: [outer, C0, inner]
input1: [outer, C1, inner]
input2: [outer, C2, inner]
output: [outer, C0+C1+C2, inner]
```

### 2. 应用场景

Concat 在神经网络中非常常见：

- U-Net、FPN 等网络融合不同尺度的特征；
- DenseNet 将前面各层的 feature map 拼接后传给后续层；
- 多分支网络将不同分支结果合并；
- 多模态模型拼接文本、图像或音频特征；
- Q、K、V 或不同专家输出的组织；
- Tensor Parallel、Pipeline Parallel 后重新拼接分片。

### 3. 为什么需要优化

Concat 几乎没有数学计算，本质上是：

```
从多个地址读取数据
→ 计算目标偏移
→ 写入一个连续输出
```

因此它通常是纯粹的 **memory-bound 算子**。

性能上限主要由这些因素决定：

- 实际 GM 读写带宽；
- 每次 DataCopy 的数据块大小；
- GM 地址是否对齐；
- 输入张量是否很多且很小；
- 拼接维度是否为最后一维；
- 是否产生大量非连续小块搬运；
- Kernel 启动和 Host 侧参数解析开销。

Ascend C 官方最佳实践也强调，纯搬运算子应尽量增大单次搬运块，改善 GM 地址对齐，并复用 VECIN/VECOUT Buffer。

### 4. 优化难点

#### 拼接维度的位置

如果 `dim=0`，每个输入通常可以视为一整块连续内存：

```
[input0][input1][input2]
```

这是最简单的情形。

如果 `dim` 是中间维度，例如 `[N, C, H, W]` 沿 C 拼接，实际需要对每一个 `N` 分别搬运：

```
input0[n] → output[n, 0:C0]
input1[n] → output[n, C0:C0+C1]
```

搬运会被拆成许多较小的 segment。

如果沿最后一维拼接，每一行都要交替从多个输入读取，容易出现大量短 burst。

#### 多输入负载不均衡

按"输入张量数量"分核可能极不均衡：

```
input0 = 1 MB
input1 = 4 KB
input2 = 4 KB
```

合理的切分单位应是**总搬运字节数或输出区间**，而不是 tensor 数量。

#### 非对齐尾块

赛题特意说明维度不一定是 32 的倍数，意味着必须处理：

- 非 32B 对齐长度；
- 输入和输出地址偏移后的非对齐；
- 尾块覆盖和越界；
- int8、float16、float32 对齐单位不同。

Ascend C 提供 `DataCopyPad` 等接口处理非对齐数据，而较新的最佳实践还建议在多块非对齐场景下减少无效填充数据的搬运。

### 5. 常见优化思路

第一版通常把维度压缩为：

```
outer × concat_axis × inner
```

然后针对不同情况设计 Tiling Key：

```
Key 0：dim == 0，整块连续搬运
Key 1：inner 很大，每次搬运一个或多个完整 inner
Key 2：inner 很小，合并多个 segment 后搬运
Key 3：输入数量很多的小 Tensor
Key 4：非对齐尾块
```

主要优化包括：

- 根据输出字节区间进行多核切分；
- 预先计算各输入在输出中的 prefix offset；
- 尽量把多个小搬运合并为较大的 DataCopy；
- 使用 Double Buffer 隐藏 GM↔UB 搬运延迟；
- 让每个核处理连续输出区域，避免多个核写相邻小区域；
- 对 `dim=0`、最后一维和中间维分别专门实现；
- 小输入场景减少 TPipe、队列和循环开销。

Ascend C 的 Tiling 用于描述多核切分和核内分块，并以数据局部性、流水并行和片上存储约束为依据；Double Buffer 则可以让不同流水任务重叠。
