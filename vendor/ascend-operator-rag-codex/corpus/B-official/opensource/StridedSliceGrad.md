# StridedSliceGrad 算子 README（ops-math/conversion/strided_slice_grad）

- 来源（官方仓）: https://gitcode.com/cann/ops-math/tree/master/conversion/strided_slice_grad
- 来源（抓取镜像）: https://github.com/hicann/ops-math/tree/master/conversion/strided_slice_grad
- 抓取日期: 2026-12-07

---

## StridedSliceGrad

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Ascend 950PR&950DT系列产品 | √ |
| Atlas A3系列产品 | √ |
| Atlas A2系列产品 | √ |
| Atlas 200I/500 A2推理产品 | × |
| Atlas推理系列产品 | √ |
| Atlas训练系列产品 | √ |

## 功能说明

- 算子功能：将子张量的梯度映射回原始张量的对应位置。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| shape | 输入 | 输入tensor | INT32、INT64 | ND |
| begin | 输入 | 起始位置 | INT32、INT64 | ND |
| end | 输入 | 结束位置 | INT32、INT64 | ND |
| strides | 输入 | 步长 | INT32、INT64 | ND |
| dy | 输入 | 梯度 | FLOAT16、BFLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、COMPLEX32、COMPLEX64 | ND |
| begin_mask | 输入属性 | 输入格式 | INT | - |
| end_mask | 输入属性 | 输入格式 | INT | - |
| ellipsis_mask | 输入属性 | 输入格式 | INT | - |
| new_axis_mask | 输入属性 | 输入格式 | INT | - |
| shrink_axis_mask | 输入属性 | 输入格式 | INT | - |
| output | 输出 | 填充后的梯度张量 | FLOAT16、BFLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、COMPLEX32、COMPLEX64 | ND |

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| 图模式调用 | test_geir_strided_slice_grad | 通过算子IR构图方式调用StridedSliceGrad算子。 |
| aclnn接口 | test_aclnn_strided_slice_grad | 通过 aclnnStridedSliceGrad 接口方式调用StridedSliceGrad算子。 |
