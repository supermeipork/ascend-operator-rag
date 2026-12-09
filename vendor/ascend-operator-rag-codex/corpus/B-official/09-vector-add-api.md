# Add（双目指令 / 矢量计算基础算术）

- 来源： https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1/API/ascendcopapi/atlasascendc_api_07_0035.html
- 文档版本： CANN 社区版 8.3.RCX（Ascend C 算子开发接口 / 基础 API / 矢量计算）；同页另见 CANN 商用版 8.0.0 版（atlasascendc_api_07_0035）
- 抓取日期： 2026-12-07
- 抓取说明： 该页为 JS 渲染页，正文经昇腾社区文档索引获取，内容与原页一致。
- 代表性说明： 本页以 Add 为例；Mul、Sub、Div、Max、Min 等双目矢量接口的原型结构与 mask/repeat 语义与 Add 相同（参数名在部分版本中写作 dstLocal/src0Local/src1Local、calCount、repeatTimes）。

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| Atlas A3 训练系列产品 / Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品 / Atlas A2 推理系列产品 | √ |
| Atlas 200I/500 A2 推理产品 | √ |
| Atlas 推理系列产品 AI Core | √ |
| Atlas 推理系列产品 Vector Core | x |
| Atlas 训练系列产品 | √ |

## 功能说明

按元素求和。计算公式如下（商用版表述：其中 PAR 表示矢量计算单元一个迭代能够处理的元素个数）：dst = src0 + src1。

## 函数原型

- 整个 tensor 参与计算

```cpp
dst = src0 + src1;
```

- tensor 前 n 个数据计算

```cpp
template <typename T>
__aicore__ inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
    const LocalTensor<T>& src1, const int32_t& count)
```

- tensor 高维切分计算
  - mask 逐 bit 模式

```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
    const LocalTensor<T>& src1, uint64_t mask[], const uint8_t repeatTime,
    const BinaryRepeatParams& repeatParams)
```

  - mask 连续模式

```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
    const LocalTensor<T>& src1, uint64_t mask, const uint8_t repeatTime,
    const BinaryRepeatParams& repeatParams)
```

## 参数说明

**表1 模板参数说明**

| 参数名 | 描述 |
| --- | --- |
| T | 操作数数据类型。Atlas 训练系列产品，支持的数据类型为：half、int32_t、float。Atlas 推理系列产品 AI Core，支持的数据类型为：half、int16_t、int32_t、float。Atlas A2 训练系列产品 / Atlas A2 推理系列产品，支持的数据类型为：half、int16_t、int32_t、float。Atlas A3 训练系列产品 / Atlas A3 推理系列产品，支持的数据类型为：half、int16_t、int32_t、float。Atlas 200I/500 A2 推理产品，支持的数据类型为：half、int16_t、int32_t、float。 |
| isSetMask | 是否在接口内部设置 mask。true，表示在接口内部设置 mask。false，表示在接口外部设置 mask，开发者需要使用 SetVectorMask 接口设置 mask 值。这种模式下，本接口入参中的 mask 值必须设置为占位符 MASK_PLACEHOLDER。 |

**表2 参数说明**

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| dst | 输出 | 目的操作数。类型为 LocalTensor，支持的 TPosition 为 VECIN/VECCALC/VECOUT。LocalTensor 的起始地址需要 32 字节对齐。 |
| src0、src1 | 输入 | 源操作数。类型为 LocalTensor，支持的 TPosition 为 VECIN/VECCALC/VECOUT。LocalTensor 的起始地址需要 32 字节对齐。两个源操作数的数据类型需要与目的操作数保持一致。 |
| count | 输入 | 参与计算的元素个数。 |
| mask[]/mask | 输入 | mask 用于控制每次迭代内参与计算的元素。逐 bit 模式：可以按位控制哪些元素参与计算，bit 位的值为 1 表示参与计算，0 表示不参与。mask 为数组形式，数组长度和数组元素的取值范围和操作数的数据类型有关。当操作数为 16 位时，数组长度为 2，mask[0]、mask[1]∈[0, 2^64-1] 并且不同时为 0；当操作数为 32 位时，数组长度为 1，mask[0]∈(0, 2^64-1]；当操作数为 64 位时，数组长度为 1，mask[0]∈(0, 2^32-1]。例如，mask=[8, 0]，8=0b1000，表示仅第 4 个元素参与计算。连续模式：表示前面连续的多少个元素参与计算。取值范围和操作数的数据类型有关，数据类型不同，每次迭代内能够处理的元素个数最大值不同。当操作数为 16 位时，mask∈[1, 128]；当操作数为 32 位时，mask∈[1, 64]；当操作数为 64 位时，mask∈[1, 32]。 |
| repeatTime | 输入 | 重复迭代次数。矢量计算单元，每次读取连续的 256Bytes 数据进行计算，为完成对输入数据的处理，必须通过多次迭代（repeat）才能完成所有数据的读取与计算。repeatTime 表示迭代的次数。关于该参数的具体描述请参考如何使用 Tensor 高维切分计算 API（商用版表述为：请参考通用参数说明）。 |
| repeatParams | 输入 | 控制操作数地址步长的参数。BinaryRepeatParams 类型，包含操作数相邻迭代间相同 datablock 的地址步长，操作数同一迭代内不同 datablock 的地址步长等参数。相邻迭代间的地址步长参数说明请参考 repeatStride；同一迭代内 datablock 的地址步长参数说明请参考 dataBlockStride。 |

## 返回值说明

无

## 支持的型号

- Atlas 训练系列产品
- Atlas 推理系列产品 AI Core
- Atlas A2 训练系列产品/Atlas 800I A2 推理产品
- Atlas 200I/500 A2 推理产品

## 约束说明

- 使用 tensor 高维切分计算接口时，节省地址空间，开发者可以定义一个 Tensor，供源操作数与目的操作数同时使用（即地址重叠），相关约束以原页为准（抓取索引中该条后续内容被截断）。

## 调用示例

本样例只展示 Compute 流程中的部分代码（原页示例在抓取索引中被截断）。典型用法与 DataCopy 页示例一致：在 Compute 中对队列出队的 LocalTensor 调用 `Add(dstLocal, src0Local, src1Local, 512)` 完成 512 个元素的前 n 个数据计算。
