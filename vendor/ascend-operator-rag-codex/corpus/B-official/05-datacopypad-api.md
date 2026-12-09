# DataCopyPad（ISASI）— 非对齐数据搬运接口

- 来源： https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0265.html
- 文档版本： CANN 社区版 9.1.0-beta.2（Ascend C 算子开发接口 / 基础 API）
- 抓取日期： 2026-12-07

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |
| Atlas 200I/500 A2 推理产品 | √ |
| Atlas 推理系列产品 AI Core | x |
| Atlas 推理系列产品 Vector Core | x |
| Atlas 训练系列产品 | x |

## 功能说明

该接口提供数据非对齐搬运的功能，其中从 Global Memory 搬运数据至 Local Memory 时，可以根据开发者的需要自行填充数据。

## 函数原型

### dataCopyParams 为 DataCopyExtParams 类型（相比 DataCopyParams，支持的操作数步长等参数取值范围更大）

- 通路：Global Memory -> Local Memory

```cpp
template <typename T, PaddingMode mode = PaddingMode::Normal>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
    const DataCopyExtParams& dataCopyParams, const DataCopyPadExtParams<T>& padParams)

template <typename T>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
    const DataCopyExtParams& dataCopyParams, const DataCopyPadExtParams<T>& padParams)
```

- 通路：Local Memory -> Global Memory

```cpp
template <typename T, PaddingMode mode = PaddingMode::Normal>
__aicore__ inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
    const DataCopyExtParams& dataCopyParams)

template <typename T>
__aicore__ inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
    const DataCopyExtParams& dataCopyParams)
```

- 通路：Local Memory -> Local Memory，实际搬运过程是 VECIN/VECOUT -> GM -> TSCM

```cpp
template <typename T>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const DataCopyExtParams& dataCopyParams, const Nd2NzParams& nd2nzParams)
```

### dataCopyParams 为 DataCopyParams 类型

- 通路：Global Memory -> Local Memory

```cpp
template<typename T, PaddingMode mode = PaddingMode::Normal>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
    const DataCopyParams& dataCopyParams, const DataCopyPadParams& padParams)

template<typename T>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
    const DataCopyParams& dataCopyParams, const DataCopyPadParams& padParams)
```

- 通路：Local Memory -> Global Memory

```cpp
template<typename T, PaddingMode mode = PaddingMode::Normal>
__aicore__ inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
    const DataCopyParams& dataCopyParams)

template<typename T>
__aicore__ inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
    const DataCopyParams& dataCopyParams)
```

- 通路：Local Memory -> Local Memory，实际搬运过程是 VECIN/VECOUT -> GM -> TSCM

```cpp
template<typename T>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const DataCopyParams& dataCopyParams, const Nd2NzParams& nd2nzParams)
```

不同产品型号对函数原型的支持存在差异，请参考下表中的支持度信息，选择产品型号支持的函数原型进行开发。

**表1 不同产品型号对函数原型的支持度**

| 产品型号 | 支持的数据传输通路 | 是否支持设置数据搬运模式 mode |
| --- | --- | --- |
| Ascend 950PR/Ascend 950DT | GM->VECIN/VECOUT、GM->A1/B1、GM->TSCM、VECIN/VECOUT->GM、A1/B1->GM、VECIN/VECOUT->TSCM、GM->VECCALC | 是 |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | GM->VECIN/VECOUT、VECIN/VECOUT->GM、VECIN/VECOUT->TSCM | 否 |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | GM->VECIN/VECOUT、VECIN/VECOUT->GM、VECIN/VECOUT->TSCM | 否 |
| Atlas 200I/500 A2 推理产品 | GM->VECIN/VECOUT、VECIN/VECOUT->GM | 否 |

## 参数说明

**表2 模板参数说明**

| 参数名 | 描述 |
| --- | --- |
| T | 操作数以及 paddingValue（待填充数据值）的数据类型。Ascend 950PR/Ascend 950DT 支持：bool/int8_t/uint8_t/int16_t/uint16_t/half/bfloat16_t/int32_t/uint32_t/float/complex32/int64_t/uint64_t/double/complex64。Atlas A3 训练/推理系列产品支持：half/bfloat16_t/int16_t/uint16_t/float/int32_t/uint32_t/int8_t/uint8_t/int64_t/uint64_t/double。Atlas A2 训练/推理系列产品支持：half/bfloat16_t/int16_t/uint16_t/float/int32_t/uint32_t/int8_t/uint8_t/int64_t/uint64_t/double。Atlas 200I/500 A2 推理产品支持：int8_t/uint8_t/half/bfloat16_t/int16_t/uint16_t/float/int32_t/uint32_t。 |
| mode | 配置数据搬运模式。PaddingMode 类型，定义如下：`enum class PaddingMode : uint8_t { Normal = 0, // 默认模式，与原有数据搬运格式保持一致，每次数据搬运都会补齐至32字节对齐； Compact, // 紧凑模式，允许单次搬运不对齐，统一在整块数据末尾补齐至32字节对齐 };` |

**表3 接口参数说明**

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| dst | 输出 | 目的操作数，类型为 LocalTensor 或 GlobalTensor。LocalTensor 的起始地址需要保证 32 字节对齐。GlobalTensor 的起始地址无地址对齐约束。 |
| src | 输入 | 源操作数，类型为 LocalTensor 或 GlobalTensor。LocalTensor 的起始地址需要保证 32 字节对齐。GlobalTensor 的起始地址无地址对齐约束。 |
| dataCopyParams | 输入 | 搬运参数。DataCopyExtParams 类型，具体参数说明请参考表4。DataCopyParams 类型，具体参数说明请参考表5。 |
| padParams | 输入 | 从 Global Memory 搬运数据至 Local Memory 时，可以根据开发者需要，在搬运数据左边或右边填充数据。padParams 是用于控制数据填充过程的参数。DataCopyPadExtParams 类型，具体参数请参考表6。DataCopyPadParams 类型，具体参数请参考表7。 |
| nd2nzParams | 输入 | 从 VECIN/VECOUT->TSCM 进行数据搬运时，可以进行 ND 到 NZ 的数据格式转换。nd2nzParams 是用于控制数据格式转换的参数，Nd2NzParams 类型。**注意：Nd2NzParams 的 ndNum 仅支持设置为 1**。 |

下文表格中列出的结构体参数定义请参考 `${INSTALL_DIR}/include/ascendc/basic_api/interface/kernel_struct_data_copy.h`，`${INSTALL_DIR}` 请替换为 CANN 软件安装后文件存储路径。

**表4 DataCopyExtParams 结构体参数定义**

| 参数名称 | 含义 |
| --- | --- |
| blockCount | 指定该指令包含的连续传输数据块个数，数据类型为 uint16_t，取值范围：blockCount∈[1, 4095]。 |
| blockLen | 指定该指令每个连续传输数据块长度，**该指令支持非对齐搬运**，**每个连续传输数据块长度单位为字节**。数据类型为 uint32_t，取值范围：blockLen∈[1, 2097151]，**blockLen 必须是 sizeof(T) 的整数倍，需要注意 UB 不要超限**。 |
| srcStride | 源操作数，相邻连续数据块的间隔（前面一个数据块的尾与后面数据块的头的间隔）。**如果源操作数的逻辑位置为 VECIN/VECOUT，则单位为 dataBlock(32字节)；如果源操作数的逻辑位置为 GM，则单位为字节**。数据类型为 uint32_t，srcStride 不要超出该数据类型的取值范围。特别地，针对 Ascend 950PR/Ascend 950DT：数据类型为 int64_t，如果源操作数的逻辑位置为 VECIN/VECOUT，取值范围为 [0, 65535]；如果源操作数的逻辑位置为 GM，取值范围为 [-blockLen, 2^40-1]。 |
| dstStride | 目的操作数，相邻连续数据块间的间隔（前面一个数据块的尾与后面数据块的头的间隔）。**如果目的操作数的逻辑位置为 VECIN/VECOUT，则单位为 dataBlock(32字节)；如果目的操作数的逻辑位置为 GM，则单位为字节**。数据类型为 uint32_t，dstStride 不要超出该数据类型的取值范围。特别地，针对 Ascend 950PR/Ascend 950DT：数据类型为 int64_t，如果目的操作数的逻辑位置为 VECIN/VECOUT，取值范围为 [0, 65535]；如果目的操作数的逻辑位置为 GM，取值范围为 [0, 2^40-1]。 |
| rsv | 保留字段。 |

**表5 DataCopyParams 结构体参数定义**

| 参数名称 | 含义 |
| --- | --- |
| blockCount | 指定该指令包含的连续传输数据块个数，数据类型为 uint16_t，取值范围：blockCount∈[1, 4095]。 |
| blockLen | 指定该指令每个连续传输数据块长度，**该指令支持非对齐搬运**，**每个连续传输数据块长度单位为字节**。数据类型为 uint16_t，blockLen 不要超出该数据类型的取值范围，**blockLen 必须是 sizeof(T) 的整数倍**。 |
| srcStride | 源操作数，相邻连续数据块的间隔（前面一个数据块的尾与后面数据块的头的间隔），**如果源操作数的逻辑位置为 VECIN/VECOUT，则单位为 dataBlock(32字节)；如果源操作数的逻辑位置为 GM，则单位为字节**。数据类型为 uint16_t，srcStride 不要超出该数据类型的取值范围。 |
| dstStride | 目的操作数，相邻连续数据块间的间隔（前面一个数据块的尾与后面数据块的头的间隔），**如果目的操作数的逻辑位置为 VECIN/VECOUT，则单位为 dataBlock(32字节)；如果目的操作数的逻辑位置为 GM，则单位为字节**。数据类型为 uint16_t，dstStride 不要超出该数据类型的取值范围。 |

**表6 DataCopyPadExtParams\<T\> 结构体参数定义**

| 参数名称 | 含义 |
| --- | --- |
| isPad | 是否需要填充用户自定义的数据，取值范围：true，false。true：填充 padding value。false：表示用户不需要指定填充值，会默认填充随机值。 |
| leftPadding | 连续搬运数据块左侧需要补充的数据范围，单位为元素个数。**leftPadding、rightPadding 所占的字节数均不能超过 32 字节。** |
| rightPadding | 连续搬运数据块右侧需要补充的数据范围，单位为元素个数。**leftPadding、rightPadding 所占的字节数均不能超过 32 字节。** |
| paddingValue | 左右两侧需要填充的数据值，需要保证在数据占用字节范围内。数据类型和源操作数保持一致，T 数据类型。**当数据类型长度为 64 位时，该参数只能设置为 0。** |

**表7 DataCopyPadParams 结构体参数定义**

| 参数名称 | 含义 |
| --- | --- |
| isPad | 是否需要填充用户自定义的数据，取值范围：true，false。true：填充 padding value。false：表示用户不需要指定填充值，会默认填充随机值。 |
| leftPadding | 连续搬运数据块左侧需要补充的数据范围，单位为元素个数。**leftPadding、rightPadding 所占的字节数均不能超过 32 字节。** |
| rightPadding | 连续搬运数据块右侧需要补充的数据范围，单位为元素个数。**leftPadding、rightPadding 所占的字节数均不能超过 32 字节。** |
| paddingValue | 左右两侧需要填充的数据值，需要保证在数据占用字节范围内。uint64_t 数据类型，且该参数只能设置为 0。 |

## 配置示例说明

### GM -> VECIN/VECOUT

参数解释：

- 当 blockLen+leftPadding+rightPadding 满足 32 字节对齐时，若 isPad 为 false，左右两侧填充的数据值会默认为随机值；否则为 paddingValue。
- 当 blockLen+leftPadding+rightPadding 不满足 32 字节对齐时，框架会填充一些假数据 dummy，保证左右填充的数据和 blockLen、假数据为 32 字节对齐。若 leftPadding、rightPadding 都为 0：dummy 会默认填充待搬运数据块的第一个元素值；若 leftPadding/rightPadding 不为 0：isPad 为 false，左右两侧填充的数据值和 dummy 值均为随机值；否则为 paddingValue。

配置示例1：

- blockLen 为 64，每个连续传输数据块包含 64 字节；srcStride 为 1，因为源操作数的逻辑位置为 GM，srcStride 的单位为字节，也就是说源操作数相邻数据块之间间隔 1 字节；dstStride 为 1，因为目的操作数的逻辑位置为 VECIN/VECOUT，dstStride 的单位为 DataBlock 数量（每 DataBlock 为 32 字节），也就是说目的操作数相邻数据块之间间隔 1 个 dataBlock。
- blockLen+leftPadding+rightPadding 满足 32 字节对齐，isPad 为 false，左右两侧填充的数据值会默认为随机值；否则为 paddingValue。此处示例中，leftPadding、rightPadding 均为 0，则不填充。

配置示例2：

- blockLen 为 47，每个连续传输数据块包含 47 字节；srcStride 为 1，表示源操作数相邻数据块之间间隔 1 字节；dstStride 为 1，表示目的操作数相邻数据块之间间隔 1 个 dataBlock。
- blockLen+leftPadding+rightPadding 不满足 32 字节对齐，leftPadding、rightPadding 均为 0：dummy 会默认填充待搬运数据块的第一个元素值。

配置示例3：

- blockLen 为 48，每个连续传输数据块包含 48 字节；srcStride 为 -48，表示源操作数相邻数据块之间间隔 -48 字节，相当于每次传输的连续数据块都是同一块；dstStride 为 1，表示目的操作数相邻数据块之间间隔 1 个 dataBlock。

### VECIN/VECOUT -> GM

- 当每个连续传输数据块长度 blockLen 为 32 字节对齐时：blockLen 为 64，每个连续传输数据块包含 64 字节；srcStride 为 1，因为源操作数的逻辑位置为 VECIN/VECOUT，srcStride 的单位为 dataBlock(32字节)，也就是说源操作数相邻数据块之间间隔 1 个 dataBlock；dstStride 为 1，因为目的操作数的逻辑位置为 GM，dstStride 的单位为字节，也就是说目的操作数相邻数据块之间间隔 1 字节。
- 当每个连续传输数据块长度 blockLen 不满足 32 字节对齐，由于 Unified Buffer 要求 32 字节对齐，框架在搬出时会自动补充一些假数据来保证对齐，但在搬到 GM 时会自动将填充的假数据丢弃掉。示例：blockLen 为 47，每个连续传输数据块包含 47 字节，不满足 32 字节对齐；srcStride 为 1，表示源操作数相邻数据块之间间隔 1 个 dataBlock；dstStride 为 1，表示目的操作数相邻数据块之间间隔 1 字节。框架在搬出时会自动补充 17 字节的假数据来保证对齐，搬到 GM 时再自动将填充的假数据丢弃掉。

### VECIN/VECOUT -> TSCM

**注意：**内部实现涉及 AIC 和 AIV 之间的通信，实际搬运路径为 VECIN/VECOUT->GM->TSCM，**发送通信消息会有开销，性能会受到影响**。

示例中数据类型为 half，单个 datablock（32 字节）含有 16 个 half 元素，源操作数中的 A1~A6、B1~B6、C1~C6 为需要进行搬运的数据。

从 VECIN/VECOUT->GM 的搬运，数据存储格式没有发生转变，依然是 ND：

- **blockCount** 为需要搬运的连续传输数据块个数，设置为 3；
- **blockLen** 为一个连续传输数据块的大小（单位为字节），设置为 6 * 32 = 192；
- **srcStride** 为源操作数相邻连续数据块的间隔，源操作数逻辑位置为 VECIN/VECOUT，其单位为 datablock，两个连续传输数据块（A1~A6、B1~B6）中间相隔 1 个 A7，因此 srcStride 设置为 1；
- **dstStride** 为目的操作数相邻连续数据块间的间隔，目的操作数逻辑位置为 GM，其单位为字节，两个连续传输数据块（A1~A6、B1~B6）中间相隔 2 个空白的 datablock，因此 dstStride 设置为 64 字节。

从 GM->TSCM 的搬运，数据存储格式由 ND 转换为 NZ：

- **ndNum** 固定为 1，即 A1~A6、B1~B6、C1~C6 视作一整个 ndMatrix；
- **nValue** 为 ndMatrix 的行数，即为 3 行；
- **dValue** 为 ndMatrix 中一行包含的元素个数，即为 6 * 16 = 96 个元素；
- **srcNdMatrixStride** 为相邻 ndMatrix 之间的距离，因为仅涉及 1 个 ndMatrix，所以可填为 0；
- **srcDValue** 表明 ndMatrix 的第 x 行和第 x+1 行所相隔的元素个数，如 A1~B1 的距离，即为 8 个 datablock，8 * 16 = 128 个元素；
- **dstNzC0Stride** 为 src 同一行的相邻 datablock 在 NZ 矩阵中相隔 datablock 数，如 A1~A2 的距离，即为 7 个 datablock（A1 + 空白 + B1 + 空白 + C1 + 空白 * 2）；
- **dstNzNStride** 为 src 中 ndMatrix 的相邻行在 NZ 矩阵中相隔多少个 datablock，如 A1~B1 的距离，即为 2 个 datablock（A1 + 空白）；
- **dstNzMatrixStride** 为相邻 NZ 矩阵之间的元素个数，因为仅涉及 1 个 NZ 矩阵，所以可以填为 1。

### 搬运模式的配置示例

- Normal 模式：blockLen 为 48，每个连续传输数据块包含 48 字节；srcStride 为 0，因为源操作数的逻辑位置为 GM，srcStride 的单位为字节，即源操作数相邻数据块之间紧密排列；dstStride 为 0，因为目的操作数的逻辑位置为 VECIN、VECOUT，dstStride 的单位为 DataBlock（32 字节），目的操作数相邻数据块之间无间隔，注意数据块包含 leftPadding/rightPadding 数据。blockLen + leftPadding + rightPadding 满足 32 字节对齐，isPad 为 false，左右两侧填充的数据值会默认为随机值，否则为 paddingValue。此处示例中，leftPadding 为 0，rightPadding 为 16，每个连续传输数据块都会在右侧填充 16 字节。目的操作数的总长度为 192 字节。
- Compact 模式：blockLen 为 48，每个连续传输数据块包含 48 字节；srcStride 为 0；dstStride 为 0，目的操作数相邻数据块之间紧密排列，不会填充数据。blockLen * blockCount + leftPadding + rightPadding 满足 32 字节对齐，isPad 为 false，左右两侧填充的数据值会默认为随机值，否则为 paddingValue。此处示例中，leftPadding 为 0，rightPadding 为 16，在最后一个数据块右侧填充 16 字节。目的操作数的总长度为 160 字节。

## 返回值说明

无

## 约束说明

- leftPadding、rightPadding 的字节数均不能超过 32 字节。
- 针对 Ascend 950PR/Ascend 950DT，VECIN/VECOUT->TSCM 通路，仅支持如下数据类型：half、bfloat16_t、int16_t、uint16_t、float、int32_t、uint32_t、int8_t、uint8_t、int64_t、uint64_t、double。

## 调用示例

本示例实现了 GM->VECIN->GM 的非对齐搬运过程。

```cpp
AscendC::DataCopyExtParams copyParams{1, 20 * sizeof(half), 0, 0, 0};
AscendC::DataCopyPadExtParams<half> padParams{true, 0, 2, 0};
// 从GM->VECIN搬运40字节
AscendC::DataCopyPad(dstGlobal, src0Global, copyParams, padParams);
```

结果示例：

```
输入数据src0Global: [1 2 3 ... 32]
输出数据dstGlobal:[1 2 3 ... 20]
```
