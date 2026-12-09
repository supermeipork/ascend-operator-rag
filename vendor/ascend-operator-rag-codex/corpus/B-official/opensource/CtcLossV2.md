# CtcLossV2 算子 README（ops-nn/loss/ctc_loss_v2）

- 来源（官方仓）: https://gitcode.com/cann/ops-nn/tree/master/loss/ctc_loss_v2
- 来源（抓取镜像）: https://github.com/hicann/ops-nn/tree/master/loss/ctc_loss_v2
- 抓取日期: 2026-12-07

---

## CtcLossV2

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Ascend 950PR&950DT系列产品 | √ |
| Atlas A3系列产品 | √ |
| Atlas A2系列产品 | √ |
| Atlas 200I/500 A2推理产品 | × |
| Atlas推理系列产品 | × |
| Atlas训练系列产品 | × |

## 功能说明

- 算子功能：计算连接时序分类损失值。

- 计算公式：

  定义 $y_{k}^{t}$ 表示在时刻 $t$ 时真实字符为 $k$ 的概率（一般地，$y_{k}^{t}$ 是经过softmax之后的输出矩阵中的一个元素）。将字符集 $L'$ 可以构成的所有序列的集合称为 $L'^T$，将 $L'^T$ 中的任意一个序列称为路径，并标记为 $π$。$π$ 的分布为公式(1)：

$$
p(π|x)=\prod_{t=1}^{T}y^{t}_{π_{t}}, \forall π \in L'^{T}. \tag{1}
$$

  定义多对一（many to one）映射 B: $L'^T \to L^{\leq T}$，通过映射B计算得到 $l \in L^{\leq T}$ 的条件概率，等于对应于 $l$ 的所有可能路径的概率之和，公式(2)：

$$
p(l|x)=\sum_{π \in B^{-1}(l)}p(π|x). \tag{2}
$$

  将找到使 $p(l|x)$ 值最大的 $l$ 的路径的任务称为解码，公式(3)：

$$
h(x)=arg\ max_{l \in L^{\leq T}}\ p(l|x). \tag{3}
$$

  当zeroInfinity为True时，h(x) 在 h(x) == Inf 或 -Inf 时取 0，否则取 h(x)。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| log_probs | 输入 | 表示输出的对数概率，公式中的y。 | FLOAT16、FLOAT、BFLOAT16 | ND |
| target | 输入 | 表示包含目标序列的标签，公式中的π。 | INT64、INT32、BOOL、FLOAT、FLOAT16 | ND |
| input_lengths | 输入 | 表示输入序列的实际长度，公式中的T为inputLengths中的元素。 | int64_t | ND |
| target_lengths | 输入 | 表示目标序列的实际长度，公式中的l的长度为targetLengths中的元素。 | int64_t | ND |
| neg_log_likelihood | 输出 | 表示输出的损失值，公式中的h。 | 与log_probs一致 | ND |
| log_alpha | 输出 | 表示输入到目标的可能跟踪的概率，公式中的p(l\|x)。 | 与log_probs一致 | ND |

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| aclnn调用 | test_aclnn_ctc_loss_v2 | 通过 aclnnCtcLoss 接口方式调用CtcLossV2算子。 |
