# DataCopy — 数据搬运接口

- 来源： https://www.hiascend.com/doc_center/source/zh/canncommercial/70RC1/operatordev/Ascendcopdevg/atlasascendc_api_07_0143.html
- 文档版本： CANN 商用版 7.0.RC1（Ascend C 算子开发指南 / 数据搬运 API）
- 抓取日期： 2026-12-07
- 说明： 该页为 DataCopy 接口的合并参考页（普通/增强/切片/随路格式转换四类搬运）。较新版本（CANN 9.x）中 DataCopy 普通搬运的参数语义与本页一致：blockLen 单位为 data block（32B）、calCount 搬运量须 32B 对齐。

## 功能说明

数据搬运接口，支持的数据传输通路如下：

GM->A1, GM->B1, CO1->CO2, CO2->GM, GM->VECIN, VECIN->VECOUT, VECOUT->GM

## 定义原型

**普通数据搬运 0 级接口，适用于连续和不连续数据搬运：**

- 通路：GM->VECIN, GM->A1, GM->B1

```cpp
template <typename T>
void DataCopy(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGlobal, const DataCopyParams& intriParams);
```

- 通路：VECIN->VECOUT

```cpp
template <typename T>
void DataCopy(const LocalTensor<T>& dstLocal, const LocalTensor <T>& srcLocal, const DataCopyParams& intriParams);
```

- 通路：VECOUT->GM, CO2->GM

```cpp
template <typename T>
void DataCopy(const GlobalTensor <T>& dstGlobal, const LocalTensor <T>& srcLocal, const DataCopyParams& intriParams);
```

**普通数据搬运 2 级接口，适用于连续数据搬运：**

- 通路：GM->VECIN, GM->A1, GM->B1

```cpp
template <typename T>
void DataCopy(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGlobal, const uint32_t calCount);
```

- 通路：VECIN->VECOUT

```cpp
template <typename T>
void DataCopy(const LocalTensor<T>& dstLocal, const LocalTensor <T>& srcLocal, const uint32_t calCount);
```

- 通路：VECOUT->GM, CO2->GM

```cpp
template <typename T>
void DataCopy(const GlobalTensor <T>& dstGlobal, const LocalTensor <T>& srcLocal, const uint32_t calCount);
```

**增强数据搬运 0 级接口，相比于普通数据搬运 0 级接口，搬运时增加了随路计算：**

- 通路：GM->VECIN, GM->A1, GM->B1

```cpp
template <typename T>
__aicore__ inline void DataCopy(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGlobal, const DataCopyParams& intriParams, const DataCopyEnhancedParams& enhancedParams)
```

- 通路：VECIN->VECOUT, CO1->CO2

```cpp
__aicore__ inline void DataCopy(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const DataCopyParams& intriParams, const DataCopyEnhancedParams& enhancedParams)
```

- 通路：VECOUT->GM, CO2->GM

```cpp
template <typename T>
__aicore__ inline void DataCopy(const GlobalTensor<T>& dstGlobal, const LocalTensor<T>& srcLocal, const DataCopyParams& intriParams, const DataCopyEnhancedParams& enhancedParams)
```

**切片数据搬运，主要适用于非连续 vector 数据搬运：**

- 通路：GM->VECIN

```cpp
template <typename T>
void DataCopy(const LocalTensor<T> &dstLocal, const GlobalTensor<T> &srcGlobal, const SliceInfo dstSliceInfo[], const SliceInfo srcSliceInfo[], const uint32_t dimValue = 1)
```

- 通路：VECOUT->GM, CO2->GM

```cpp
template <typename T>
void DataCopy(const GlobalTensor<T> &dstGlobal, const LocalTensor<T> &srcLocal, const SliceInfo dstSliceInfo[], const SliceInfo srcSliceInfo[], const uint32_t dimValue = 1)
```

**随路格式转换数据搬运，适用于 cube 数据搬运，在搬运时进行格式转换：**

- 通路：GM->A1, GM->B1（ND2NZ）

```cpp
template <typename T>
void DataCopy(const LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGlobal, const Nd2NzParams& intriParams);
```

- 通路：VECOUT->GM（NZ2ND）

```cpp
template <typename T>
void DataCopy(const GlobalTensor <T>& dstGlobal, const LocalTensor <T>& srcLocal, const Nz2NdParamsFull &intriParams);
```

## 参数说明（普通数据搬运）

**表1 普通数据搬运接口参数说明**

| 参数名称 | 输入/输出 | 含义 |
| --- | --- | --- |
| dstLocal, dstGlobal | 输出 | 目的操作数，类型为 LocalTensor 或 GlobalTensor。支持的数据类型为：half/int16_t/uint16_t/float/int32_t/uint32_t/int8_t/uint8_t。 |
| srcLocal, srcGlobal | 输入 | 源操作数，类型为 LocalTensor 或 GlobalTensor。支持的数据类型为：half/int16_t/uint16_t/float/int32_t/uint32_t/int8_t/uint8_t。 |
| intriParams | 输入 | 搬运参数，适用于 0 级接口。DataCopyParams 类型，DataCopyParams 结构定义请参考表2。 |
| calCount | 输入 | 参与搬运的元素个数，适用于 2 级接口。 |

**表2 DataCopyParams 结构体参数定义**

| 参数名称 | 含义 |
| --- | --- |
| blockCount | 指定该指令包含的连续传输数据块个数，取值范围：blockCount∈[1, 4095]。 |
| blockLen | 指定该指令每个连续传输数据块长度，单位为 data block（32Bytes）。取值范围：blockLen∈[1, 65535]。 |
| srcStride | 源操作数，相邻连续数据块的间隔（前面一个数据块的尾与后面数据块的头的间隔）。 |
| dstStride | 目的操作数，相邻连续数据块间的间隔（前面一个数据块的尾与后面数据块的头的间隔）。 |

样例呈现了 DataCopyParams 结构体参数的使用方法，样例中完成了 2 个连续传输数据块的搬运，每个数据块含有 8 个 block，源操作数相邻数据块之间无间隔，目的操作数相邻数据块尾与头之间间隔 1 个 block。

（补充自 CANN 8.1 文档同一接口页：dstLocal 位于 C2 时起始地址要求 64B 对齐；位于 C2PIPE2GM 时要求 128B 对齐；其他情况要求 32 字节对齐。srcLocal 起始地址要求 32 字节对齐；srcGlobal/dstGlobal 起始地址按对应数据类型所占字节数对齐。srcStride/dstStride 单位为 data block（32B），数据类型为 uint16_t；当 dstLocal 位于 C2PIPE2GM 时单位为 128B，位于 C2 时单位为 64B。）

## 参数说明（增强数据搬运）

**表3 增强数据搬运接口参数说明**

| 参数名称 | 输入/输出 | 含义 |
| --- | --- | --- |
| dstLocal, dstGlobal | 输出 | 目的操作数，类型为 LocalTensor 或 GlobalTensor。支持的数据类型为：half/int16_t/uint16_t/float/int32_t/uint32_t/int8_t/uint8_t。 |
| srcLocal, srcGlobal | 输入 | 源操作数，类型为 LocalTensor 或 GlobalTensor。支持的数据类型为：half/int16_t/uint16_t/float/int32_t/uint32_t/int8_t/uint8_t。 |
| intriParams | 输入 | 搬运参数。DataCopyParams 类型，DataCopyParams 结构定义请参考表2。 |
| enhancedParams | 输入 | 增强信息参数。DataCopyEnhancedParams 类型，DataCopyEnhancedParams 结构定义请参考表4。 |

**表4 DataCopyEnhancedParams 结构参数定义**

| 参数名称 | 含义 |
| --- | --- |
| blockMode | 数据搬移基本分形，传入 enum BlockMode，支持以下 5 种配置：BLOCK_MODE_NORMAL：表示传输单位 32B，用于除 CO1->CO2 外的其他一般情形。BLOCK_MODE_MATRIX：表示传输单位为一个 16*16 的 cube 分形，只用于 CO1->CO2。BLOCK_MODE_VECTOR：表示传输单位为一个 1*16 的 cube 分形，只用于 CO1->CO2。BLOCK_MODE_SMALL_CHANNEL：表示传输单位为一个 16*4 的 cube 分形，只用于 CO1->CO2。BLOCK_MODE_DEPTHWISE：表示传输单位为一个 16*16 的 cube 分形，提供随路 channel-split 功能，只用于 CO1->CO2。当前暂不支持。 |
| deqScale | 随路精度转换辅助参数，即量化模式，仅用于 CO1->CO2 通路。支持情况如表5所示。 |
| deqValue | 随路精度转换大小。 |
| sidStoreMode | 用于配置存储模式或 sid。在 CO1->CO2 通路、并且量化模式为 deq8/vdeq8 时，dst 一侧的每 2 个 block（对应 src 一侧的 1*16 分形）会合成 1 个 16B，该参数在此时功能表现为 storeMode，用来指定该 16B 的存储模式，支持以下配置：0：dst 每两个 block 存储于每 32B 的高 16B；1：dst 每两个 block 存储于每 32B 的低 16B；3：dst 每两个 block 连续存储。在 CO1->CO2 以外的通路，该配置表现为 sid。 |
| isRelu | 仅用于 CO1->CO2 通路，配置是否可以随路做线性整流操作。 |
| padMode | 仅用于 GM->A1/GM->B1 通路，用于随路加 pad 补齐，当前暂不支持。 |

**表5 deqScale 参数列表**

| 量化名 | src.dtype | dst.dtype |
| --- | --- | --- |
| DEQ | int32_t | half |
| DEQ | half | half |
| VDEQ | int32_t | half |
| DEQ8 | int32_t | int8_t |
| DEQ8 | int32_t | uint8_t |
| VDEQ8 | int32_t | int8_t |
| VDEQ8 | int32_t | uint8_t |
| DEQ16 | int32_t | half |
| DEQ16 | int32_t | int16_t |
| VDEQ16 | int32_t | half |
| VDEQ16 | int32_t | int16_t |

**表6 blockMode 为 BLOCK_MODE_NORMAL 时参数的单位**

| src 通路 | dst 通路 | 数据类型 | blockCount 单位 | srcStride 单位 | dstStride 单位 |
| --- | --- | --- | --- | --- | --- |
| GM | A1 | b8, b16, b32 | 32B | 32B | 32B |
| GM | B1 | b8, b16, b32 | 32B | 32B | 32B |
| GM | VECIN | b8, b16, b32 | 32B | 32B | 32B |
| VECOUT | GM | b8, b16, b32 | 32B | 32B | 32B |
| VECIN | VECOUT | b8, b16, b32 | 32B | 32B | 32B |

**表7 blockMode 为 BLOCK_MODE_MATRIX 时参数的单位**

| src 通路 | dst 通路 | 数据类型 | blockCount 单位 | srcStride 单位 | dstStride 单位 |
| --- | --- | --- | --- | --- | --- |
| CO1 | CO2 | b16 | 512B | 512B | 32B |
| CO1 | CO2 | b32 | 1024B | 1024B | 32B |

**表8 blockMode 为 BLOCK_MODE_VECTOR 时参数的单位**

| src 通路 | dst 通路 | 数据类型 | blockCount 单位 | srcStride 单位 | dstStride 单位 |
| --- | --- | --- | --- | --- | --- |
| CO1 | CO2 | b16 | 32B | 512B | 32B |
| CO1 | CO2 | b32 | 64B | 1024B | 32B |

**表9 随路精度转换支持数据类型**

| src 通路 | dst 通路 | src 数据类型 | dst 数据类型 |
| --- | --- | --- | --- |
| CO1 | CO2 | float | half |
| CO1 | CO2 | int32_t | half |
| CO1 | CO2 | int32_t | int16_t |
| CO1 | CO2 | int32_t | int8_t |
| CO1 | CO2 | int32_t | uint8_t |

## 参数说明（切片数据搬运）

**表10 切片数据搬运接口参数说明**

| 参数名称 | 输入/输出 | 含义 |
| --- | --- | --- |
| dstLocal, dstGlobal | 输出 | 目的操作数，类型为 LocalTensor 或 GlobalTensor。支持的数据类型为：half/int16_t/uint16_t/float/int32_t/uint32_t/int8_t/uint8_t。 |
| srcLocal, srcGlobal | 输入 | 源操作数，类型为 LocalTensor 或 GlobalTensor。支持的数据类型为：half/int16_t/uint16_t/float/int32_t/uint32_t/int8_t/uint8_t。 |
| srcSliceInfo/dstSliceInfo | 输入 | 目的操作数/源操作数切片信息，SliceInfo 类型，SliceInfo 具体参数请参考表11。 |
| dimValue | 输入 | 操作数维度信息，默认值为 1。 |

**表11 SliceInfo 结构参数定义**

| 参数名称 | 含义 |
| --- | --- |
| startIndex | 切片的起始元素位置。 |
| endIndex | 切片的终止元素位置。 |
| stride | 切片的间隔元素个数。 |
| burstLen | 横向切片，每一片数据的长度，当 dimValue > 1，burstLen 默认为 1。单位 32B。 |

## 参数说明（随路格式转换）

**表12 Nd2NzParams 结构体参数定义**

| 参数名称 | 含义 |
| --- | --- |
| ndNum | 传输 nd 矩阵的数目，取值范围：ndNum∈[0, 4095]。 |
| nValue | nd 矩阵的行数，取值范围：nValue∈[0, 16384]。 |
| dValue | nd 矩阵的列数，取值范围：dValue∈[0, 65535]。 |
| srcNdMatrixStride | 源操作数相邻 nd 矩阵起始地址间的偏移，取值范围：srcNdMatrixStride∈[0, 65535]，单位：element。 |
| srcDValue | 源操作数同一 nd 矩阵的相邻行起始地址间的偏移，取值范围：srcDValue∈[1, 65535]，单位：element。 |
| dstNzC0Stride | ND 转换到 NZ 格式后，源操作数中的一行会转换为目的操作数的多行。dstNzC0Stride 表示，目的 nz 矩阵中，来自源操作数同一行的多行数据相邻行起始地址间的偏移，取值范围：dstNzC0Stride∈[1, 16384]，单位：C0_SIZE（32B）。 |
| dstNzNStride | 目的 nz 矩阵中，Z 型矩阵相邻行起始地址之间的偏移。取值范围：dstNzNStride∈[1, 16384]，单位：C0_SIZE（32B）。 |
| dstNzMatrixStride | 目的 nz 矩阵中，相邻 nz 矩阵起始地址间的偏移，取值范围：dstNzMatrixStride∈[1, 65535]，单位：element。 |

ND2NZ 转换样例中参数设置值和解释说明如下：

- ndNum = 1，表示传输 nd 矩阵的数目为 1。nValue=4，矩阵的行数，也就是矩阵的高度为 4。dValue=4，矩阵的列数，也就是矩阵的宽度为 4。
- srcNdMatrixStride = 0，当前只有一个 nd 矩阵，不存在相邻 nd 矩阵起始地址间的偏移，设置为 0。同理，dstNzMatrixStride = 0。
- srcDValue = dValue，源操作数同一 nd 矩阵的相邻行起始地址间的偏移。
- dstNzC0Stride = nValue * C0_SIZE / C0_SIZE。ND 转换到 NZ 格式后，源操作数中的一行会转换为目的操作数的多行，多行数据起始地址之间的偏移为 nValue * C0_SIZE，因为该参数的单位为 C0_SIZE，所以 dstNzC0Stride = nValue * C0_SIZE / C0_SIZE。
- dstNzNStride = C0_SIZE / C0_SIZE，偏移为 C0_SIZE，因为该参数的单位为 C0_SIZE。

**表13 Nz2NdParamsFull 结构体内参数定义**

| 参数名称 | 含义 |
| --- | --- |
| ndNum | 传输 nz 矩阵的数目，取值范围：ndNum∈[0, 4095]。 |
| nValue | nz 矩阵的行数，取值范围：nValue∈[1, 8192]。 |
| dValue | nz 矩阵的列数，取值范围：dValue∈[1, 8192]。 |
| srcNdMatrixStride | 源相邻 nz 矩阵的偏移（头与头），取值范围：srcNdMatrixStride∈[1, 512]，单位 fractal_size（16*16）。 |
| srcNStride | 源同一 nz 矩阵的相邻 z 排布的偏移（头与头），取值范围：srcNStride∈[0, 4096]，单位 C0_size（16）。 |
| dstDStride | 目的 nd 矩阵的相邻行的偏移（头与头），取值范围：dstDStride∈[1, 65535]，单位：element。 |
| dstNdMatrixStride | 目的 nd 矩阵中，来自源相邻 nz 矩阵的偏移（头与头），取值范围：dstNdMatrixStride∈[1, 65535]，单位：element。 |

## 支持的型号

- Atlas 训练系列产品
- Atlas 推理系列产品 AI Core
- Atlas A2 训练系列产品

## 注意事项

- 增强搬运主要分为 CO1->CO2 及其他情况两种。
- DataCopy 的搬运量要求为 32byte 的倍数，因此使用 2 级接口时，calCount * sizeof(T) 需要 32byte 对齐，若不对齐，搬运量将对 32byte 做向下取整。
- 配置 relu 与 deqScale 的某 bit 配置冲突时，以 relu 为准。
- 切片数据搬运中的横向 burstLen 大小设置，需要用户自己通过计算：横向切片元素个数 * sizeof(T) / 32byte。横向切片元素个数 * sizeof(T) 的大小必须 32byte 的倍数。
- 切片数据搬运中的 SliceInfo 结构体数组大小和 dimValue 需要保持一致，并且不超过 8。
- 切片数据搬运中的 srcSliceInfo 数组大小和 dstSliceInfo 的大小需要保持一致，两者的结构体中的 burstLen 需要相等（srcSliceInfo[i].burstLen = dstSliceInfo[i].burstLen）。
- 切片数据搬运对参数有一定要求，建议使用者参考调用示例，并在 CPU 上仿真结果无误后，再到 NPU 侧执行。
- 如果 CO1->CO2 有随路精度转换，通路为 UB 的操作数的 blockCount 单位需要减半。
- 随路格式转换 nd2nz 只支持 GM->A1, GM->B1；nz2nd 只支持 VECOUT->GM。
- 硬件在执行数据搬运时会以 block 作为基本单位，而 1 block = 32 Byte，故使用者可以尝试通过每次指令处理 32Byte 整数倍大小的数据来提高指令的执行效率。

## 返回值

无

## 调用示例

### 普通数据搬运 2 级接口

```cpp
#include "kernel_operator.h"

namespace AscendC {
class KernelDataCopy {
public:
    __aicore__ inline KernelDataCopy() {}
    __aicore__ inline void Init(__gm__ uint8_t* src0Gm, __gm__ uint8_t* src1Gm, __gm__ uint8_t* dstGm)
    {
        src0Global.SetGlobalBuffer((__gm__ half*)src0Gm);
        src1Global.SetGlobalBuffer((__gm__ half*)src1Gm);
        dstGlobal.SetGlobalBuffer((__gm__ half*)dstGm);
        pipe.InitBuffer(inQueueSrc0, 1, 512 * sizeof(half));
        pipe.InitBuffer(inQueueSrc1, 1, 512 * sizeof(half));
        pipe.InitBuffer(outQueueDst, 1, 512 * sizeof(half));
    }
    __aicore__ inline void Process()
    {
        CopyIn();
        Compute();
        CopyOut();
    }
private:
    __aicore__ inline void CopyIn()
    {
        LocalTensor<half> src0Local = inQueueSrc0.AllocTensor<half>();
        LocalTensor<half> src1Local = inQueueSrc1.AllocTensor<half>();
        DataCopy(src0Local, src0Global, 512);
        DataCopy(src1Local, src1Global, 512);
        inQueueSrc0.EnQue(src0Local);
        inQueueSrc1.EnQue(src1Local);
    }
    __aicore__ inline void Compute()
    {
        LocalTensor<half> src0Local = inQueueSrc0.DeQue<half>();
        LocalTensor<half> src1Local = inQueueSrc1.DeQue<half>();
        LocalTensor<half> dstLocal = outQueueDst.AllocTensor<half>();
        Add(dstLocal, src0Local, src1Local, 512);
        outQueueDst.EnQue<half>(dstLocal);
        inQueueSrc0.FreeTensor(src0Local);
        inQueueSrc1.FreeTensor(src1Local);
    }
    __aicore__ inline void CopyOut()
    {
        LocalTensor<half> dstLocal = outQueueDst.DeQue<half>();
        DataCopy(dstGlobal, dstLocal, 512);
        outQueueDst.FreeTensor(dstLocal);
    }
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueueSrc0, inQueueSrc1;
    TQue<QuePosition::VECOUT, 1> outQueueDst;
    GlobalTensor<half> src0Global, src1Global, dstGlobal;
};
} // namespace AscendC

extern "C" __global__ __aicore__ void data_copy_kernel(__gm__ uint8_t* src0Gm, __gm__ uint8_t* src1Gm, __gm__ uint8_t* dstGm)
{
    AscendC::KernelDataCopy op;
    op.Init(src0Gm, src1Gm, dstGm);
    op.Process();
}
```

结果示例：

```
输入数据(src0Global): [1 2 3 ... 512]
输入数据(src1Global): [1 2 3 ... 512]
输出数据(dstGlobal):[2 4 6 ... 1024]
```

### 随路格式转换数据搬运，nz2nd（要点）

示例类 `KernelDataCopyUb2GmNz2Nd`：Init 中设置 `Nz2NdParamsFull intriParamsIn{1, 32, 32, 1, 32, 32, 1}`，按 nValue*dValue*sizeof(half) 初始化两个队列；CopyOut 中调用 `DataCopy(dstGlobal, srcOutLocalDe, intriParams)` 完成 NZ2ND 搬出。核函数入口为 `extern "C" __global__ __aicore__ void kernel_data_copy_nz2nd_ub2out(__gm__ uint8_t* src_gm, __gm__ uint8_t* dst_gm)`。

### 切片数据搬运，非连续转为连续（要点）

示例类 `KernelDataCopySliceGM2UB`：使用两组 SliceInfo（srcSliceInfo/dstSliceInfo，维度 dimValue=2）与 ShapeInfo 描述 GM 与 UB 上的 shape，CopyIn 调用 `DataCopy(srcLocal, srcGlobal, srcSliceInfo, dstSliceInfo, dimValue)`，CopyOut 调用 `DataCopy(dstGlobal, srcOutLocal, dstSliceInfo, dstSliceInfo, dimValue)`；SliceInfo 数组大小上限 K_MAX_DIM = 8。
