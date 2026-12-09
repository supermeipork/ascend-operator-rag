# SyncBatchNormGatherStats 算子 README（ops-nn/norm/sync_batch_norm_gather_stats）

- 来源（官方仓）: https://gitcode.com/cann/ops-nn/tree/master/norm/sync_batch_norm_gather_stats
- 来源（抓取镜像）: https://github.com/hicann/ops-nn/tree/master/norm/sync_batch_norm_gather_stats
- 抓取日期: 2026-12-07

---

## SyncBatchNormGatherStats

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

- 算子功能：SyncBatchNormGatherStats算子用于收集所有device的均值和方差，更新全局的均值和方差。

- 计算公式：

$$
batchMean = \frac{\sum^N_{i=0}{totalSum[i]}}{\sum^N_{i=0}{sampleCount[i]}}
$$

$$
batchVar = \frac{\sum^N_{i=0}{totalSquareSum[i]}}{\sum^N_{i=0}{sampleCount[i]}} - batchMean^2
$$

$$
batchInvstd = \frac{1}{\sqrt{batchVar + ε}}
$$

$$
runningMean = runningMean*(1-momentum) + momentum*batchMean
$$

$$
runningVar = runningVar*(1-momentum) + momentum*(batchVar* \frac{\sum^N_{i=0}{sampleCount[i]}}{\sum^N_{i=0}{sampleCount[i]}-1})
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| total_sum | 输入 | 表示各设备的通道特征和，对应公式中的totalSum。 | BFLOAT16、FLOAT16、FLOAT | ND |
| total_square_sum | 输入 | 表示各设备的通道特征平方，对应公式中的totalSquareSum。 | BFLOAT16、FLOAT16、FLOAT | ND |
| sample_count | 输入 | 表示各设备的样本计数，对应公式中的sampleCount。 | INT32 | ND |
| mean | 输入 | 表示计算过程中的均值，对应公式中的runningMean。 | BFLOAT16、FLOAT16、FLOAT | ND |
| variance | 输入 | 表示计算过程中的方差，对应公式中的runningVar。 | BFLOAT16、FLOAT16、FLOAT | ND |
| momentum | 属性 | runningMean和runningVar的指数平滑参数。 | FLOAT | - |
| eps | 属性 | 用于防止产生除0的偏移。 | FLOAT | - |
| batch_mean | 输出 | 表示全局批均值，对应公式中的batchMean。 | BFLOAT16、FLOAT16、FLOAT | ND |
| batch_invstd | 输出 | 表示标准差倒数，对应公式中的batchInvstd。 | BFLOAT16、FLOAT16、FLOAT | ND |
| mean | 输出 | 表示更新后的均值，对应公式中的runningMean。 | BFLOAT16、FLOAT16、FLOAT | ND |
| variance | 输出 | 表示更新后的方差，对应公式中的runningVar。 | BFLOAT16、FLOAT16、FLOAT | ND |

- Atlas A3系列产品、Atlas A2系列产品：参数 `totalSum`、`totalSquareSum`、`mean`、`variance`、`batchMean`、`batchInvstd` 的数据类型不支持BFLOAT16。

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn接口 | test_aclnn_sync_batch_norm_gather_stats | 通过 aclnnSyncBatchNormGatherStats 接口方式调用SyncBatchNormGatherStats算子。 |
| 图模式 | test_geir_sync_batch_norm_gather_stats | 通过算子IR构图方式调用SyncBatchNormGatherStats算子。 |
