# PReluGradUpdate 算子 README（ops-nn/activation/p_relu_grad_update）

- 来源（官方仓）: https://gitcode.com/cann/ops-nn/tree/master/activation/p_relu_grad_update
- 来源（抓取镜像）: https://github.com/hicann/ops-nn/tree/master/activation/p_relu_grad_update
- 抓取日期: 2026-12-07

---

## PReluGradUpdate

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Ascend 950PR&950DT系列产品 | √ |
| Atlas A3系列产品 | × |
| Atlas A2系列产品 | × |
| Atlas 200I/500 A2推理产品 | × |
| Atlas推理系列产品 | × |
| Atlas训练系列产品 | × |

## 功能说明

- 算子功能：激活函数，返回与输入tensor shape相同的tensor，tensor中value大于等于0时，取该value，小于0，取0。

- 计算公式：

$$
gradInput =
\begin{cases}
gradOutput, & self > 0 \\
weight \times gradOutput, & self \le 0
\end{cases}
$$

$$
update =
\begin{cases}
0, & self > 0 \\
self \times gradOutput, & self \le 0
\end{cases}
$$

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| grads | 输入 | prelu正向的输出y反向传播的梯度 | FLOAT、FLOAT16、BFLOAT16 | ND |
| features | 输入 | prelu正向的输入features | FLOAT、FLOAT16、BFLOAT16 | ND |
| weights | 输入 | prelu正向的输入weights | FLOAT、FLOAT16、BFLOAT16 | ND |
| dx | 输出 | features的梯度 | FLOAT、FLOAT16、BFLOAT16 | ND |
| update | 输出 | weights梯度计算的中间结果，用于后续reduce计算 | FLOAT、FLOAT16、BFLOAT16 | ND |

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| aclnn调用 | test_aclnn_prelu_backward | 通过 aclnnPReluBackward 接口方式调用PReluGradUpdate算子。 |
