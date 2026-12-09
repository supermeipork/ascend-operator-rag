# Host 侧 Tiling 实现（开发流程）

- 来源： https://www.hiascend.com/document/detail/zh/canncommercial/80RC22/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0130.html
- 文档版本： CANN 商用版 8.0.RC2.2（Ascend C 算子开发指南 / 开发流程）
- 抓取日期： 2026-12-07
- 抓取说明： 该页为 JS 渲染页，正文经昇腾社区文档索引获取，内容与原页一致。文末附录为另一官方页 SetBlockDim（CANN 9.1.X 参考）的内容，单独标注来源。

## Host 侧 Tiling 实现

大多数情况下，Local Memory 的存储，无法完整的容纳算子的输入与输出，需要每次搬运一部分输入进行计算然后搬出，再搬运下一部分输入进行计算，直到得到完整的最终结果，这个数据切分、分块计算的过程称之为 **Tiling**。根据算子的 shape 等信息来确定数据切分算法相关参数（比如每次搬运的块大小，以及总共循环多少次）的计算程序，称之为 **Tiling 实现**。

Tiling 实现完成后，获取到的 Tiling 切分算法相关参数，会传递给 kernel 侧，用于指导并行数据的切分。由于 Tiling 实现中完成的均为标量计算，AI Core 并不擅长，所以我们将其独立出来放在 host CPU 上执行。

Tiling 实现即为根据算子 shape 等信息来确定切分算法相关参数的过程，这里的算子 shape 等信息可以理解为是 **Tiling 实现的输入**，切分算法相关参数可以理解为是 **Tiling 实现的输出**。输入和输出都通过 Tiling 函数的参数（TilingContext* context 上下文结构）来承载。也就是说，开发者可以从上下文结构中获取算子的输入、输出以及属性信息，经过 Tiling 计算后，获取到 TilingData 数据结构（切分算法相关参数）、block_dim 变量、用于选择不同的 kernel 实现分支的 TilingKey、算子 workspace 的大小，并将这些输出设置到上下文结构中。

TilingData、block_dim、TilingKey、workspace 这些概念的具体解释如下：

- **TilingData：** 切分算法相关参数，比如每次搬运的块大小，以及总共循环多少次，通过结构体存储，由开发者自行设计。TilingData 结构定义支持单结构定义方法，也支持结构体嵌套：
  - 单结构定义方法，以平铺的形式定义，使用 BEGIN_TILING_DATA_DEF / TILING_DATA_FIELD_DEF / END_TILING_DATA_DEF 宏注册 tiling 类与字段。
  - Tiling 实现函数中对 tiling 结构成员赋值，通过生成的 set_xxx 方法或 SaveToBuffer 序列化保存。
- **BlockDim：** 规定了核函数将会在几个核上执行。例如，需要计算 8M 的数据，每个核上计算 1M 的数据，BlockDim 设置为 8，但是为了充分利用硬件资源，一般将 BlockDim 设置为硬件平台的核数，根据核数进行数据切分。
  - BlockDim 是逻辑核的概念，取值范围为 [1, 65535]。为了充分利用硬件资源，一般设置为物理核的核数或其倍数。对于耦合架构和分离架构，BlockDim 在运行时的意义和设置规则有一些区别：
    - 耦合架构：由于其 Vector、Cube 单元是集成在一起的，BlockDim 用于设置启动多个 AICore 核实例执行，不区分 Vector、Cube。AI Core 的核数可以通过 GetCoreNumAiv 或者 GetCoreNumAic 获取。
    - 分离架构：
      - 针对仅包含 Vector 计算的算子，BlockDim 用于设置启动多少个 Vector（AIV）实例执行，比如某款 AI 处理器上有 40 个 Vector 核，建议设置为 40。
      - 针对仅包含 Cube 计算的算子，BlockDim 用于设置启动多少个 Cube（AIC）实例执行，比如某款 AI 处理器上有 20 个 Cube 核，建议设置为 20。
      - 针对 Vector/Cube 融合计算的算子，启动时，按照 AIV 和 AIC 组合启动，BlockDim 用于设置启动多少个组合执行，比如某款 AI 处理器上有 40 个 Vector 和 20 个 Cube 核，一个组合是 2 个 Vector 和 1 个 Cube 核，建议设置为 20，此时会启动 20 个组合，即 40 个 Vector 和 20 个 Cube 核。**注意：该场景下，设置的 BlockDim 逻辑核的核数不能超过物理核（2 个 Vector 和 1 个 Cube 核组合为 1 个物理核）的核数。**
- **TilingKey（可选）：** TilingKey 是一个算子内为了区分不同的实现而将 kernel 代码进行区分的方法，该方法有助于优化单次调用 kernel 的性能，以及减少不必要的 icache miss 以及 scalar 耗时，类似于 C++ 的 Template 模板机制。不同的 kernel 实现分支可以通过 TilingKey 来标识，host 侧设置 TilingKey 后，可以选择对应的分支。例如，一个算子在不同的 shape 下，有不同的算法逻辑，kernel 侧可以通过 TilingKey 来选择不同的算法逻辑，在 host 侧 Tiling 算法也有差异，host/kernel 侧通过相同的 TilingKey 进行关联。kernel 侧通过 TILING_KEY_IS 宏判断当前分支。
- **WorkspaceSize（可选）：** workspace 是设备侧 Global Memory 上的一块内存。在 Tiling 函数中可以设置 workspace 的大小，框架侧会为其在申请对应大小的设备侧 Global Memory，在对应的算子 kernel 侧实现时可以使用这块 workspace 内存。
  - workspace 内存分为两部分：Ascend C API 需要的 workspace 内存和算子实现使用到的 workspace 内存（按需）。
    - AscendC API 需要预留 workspace 内存：API 在计算过程需要一些 workspace 内存作为缓存，因此算子 Tiling 函数需要为 API 预留 workspace 内存，预留内存大小通过 GetLibApiWorkSpaceSize 接口获取。

## Tiling 实现基本流程

下面以一个简单的 Add 算子为例介绍 Tiling 的实现流程。本样例中待处理数据的 Shape 大小可以平均分配到每个核上，并且可以对齐到一个 data block（32B）的大小。

**首先**完成算子 TilingData 结构定义头文件的编写，该文件命名为*“算子名称_tiling.h”*，位于算子工程的 op_host 目录下。样例代码如下：

```cpp
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)               // 注册一个tiling的类，以tiling的名字作为入参
  TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 添加tiling字段，总计算数据量
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 添加tiling字段，每个核上的分块个数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
}  // namespace optiling
#endif  // ADD_CUSTOM_TILING_H
```

具体的编写步骤如下：

1. 代码框架编写：需要增加 #ifndef... 的判断条件，防止头文件的重复包含；需要包含 register/tilingdata_base.h 头文件，tilingdata_base.h 中定义了多个用于 tilingdata 注册的宏。
2. TilingData 参数设计，TilingData 参数本质上是和并行数据切分相关的参数，本示例算子使用了 2 个 tiling 参数：totalLength、tileNum。totalLength 是指需要计算的数据量大小，tileNum 是指每个核上总计算数据分块个数。比如，totalLength 这个参数传递到 kernel 侧后，可以通过除以参与计算的核数，得到每个核上的计算量，这样就完成了多核数据的切分。
3. TilingData 结构定义，通过 BEGIN_TILING_DATA_DEF 接口定义一个 TilingData 的类，通过 TILING_DATA_FIELD_DEF 接口增加 TilingData 的两个字段 totalLength、tileNum，通过 END_TILING_DATA_DEF 接口结束 TilingData 定义。相关接口的详细说明请参考 TilingData 结构定义。

**然后**完成算子 host 实现 cpp 文件中 Tiling 函数实现，该文件命名为*“算子名称.cpp”*，位于算子工程的 op_host 目录下。样例代码如下：

```cpp
namespace optiling {
const uint32_t BLOCK_DIM = 8;
const uint32_t TILE_NUM = 8;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    TilingData tiling;
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();
    context->SetBl
```

（注：原页该代码段在抓取索引中于 `context->SetBl...` 处截断，后续为 SetBlockDim、tiling 字段赋值与 SaveToBuffer 序列化保存等步骤，未能完整获取。字段赋值与序列化的官方写法示例见文末附录 B。）

## 附录 B：GET_TILING_DATA 页中的 Host 侧 Tiling 函数示例

- 来源： https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0214.html
- 文档版本： CANN 商用版 8.5.0（Ascend C Operator Development API / Basic APIs / Kernel Tiling）

GET_TILING_DATA retrieves tiling information passed to a kernel entry point function and fills a registered TilingData structure with this data. This function is compiled in macro expansion mode. The TilingData structure needs to be defined in the corresponding operator implementation on the host to implement and register the **Tiling** function for TilingData computation.

```cpp
GET_TILING_DATA(tiling_data, tiling_arg)
```

Kernel 侧调用示例：

```cpp
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z, __gm__ uint8_t *tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd op;
    op.Init(x, y, z, tilingData.blkDim, tilingData.totalSize, tilingData.splitTile);
    op.Process();
}
```

与之匹配的 host 侧 tiling 函数示例（节选）：

```cpp
ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // ...
    TilingData tiling;  // Correspond to the TilingData structure defined in the operator host implementation.
    tiling.set_blkDim(blockDim);  // Correspond to the members in the TilingData structure defined in the operator host implementation.
    tiling.set_totalSize(totalSize);
    tiling.set_splitTile(splitTile);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    // ...
}
```

约束：GET_TILING_DATA needs to be used in the operator kernel code, and the type of the input **tiling_data** parameter does not need to be declared. Currently, the kernel launch project is not supported.

## 附录：SetBlockDim（TilingContext, gert Namespace）

- 来源： https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/maintenref/basicdataapi/atlasopapi_07_00236.html
- 文档版本： CANN 9.1.X 开发文档（References / Basic Data Structures and APIs）

### Function Usage

Sets **blockDim**, which refers to the number of Vector cores or Cube cores involved in computation.

This parameter will be deprecated in later versions. You are advised to use SetSimdNumBlocks instead.

### Prototype

```cpp
ge::graphStatus SetBlockDim(const uint32_t block_dim)
```

### Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| block_dim | Input | **blockDim** is a concept about logical cores, and its value range is [1, 65535]. To fully utilize hardware resources, set this parameter to the number of physical cores or a multiple of the number of physical cores. In coupling mode and separation mode, the meaning and setting rules of **blockDim** at runtime are different: Coupling mode: Because the Vector and Cube Units are integrated, **blockDim** is used to start multiple AI Core instances, without distinguishing between these units. The number of AI Cores can be obtained by calling GetCoreNumAiv or GetCoreNumAic. Separation mode: For operators that contain only Vector Units, **blockDim** is used to set the number of vector (AIV) instances to be started. For example, if an AI Processor has 40 vector cores, set **blockDim** to **40**. For operators that contain only Cube Units, **blockDim** is used to set the number of cube (AIC) instances to be started. For example, if an AI Processor has 20 Cube cores, set **blockDim** to **20**. Operators for Vector/Cube fusion computing are started by groups of AIVs and AICs. **blockDim** is used to set the number of groups to be started. Note: In this scenario, the number of blockDim (logical cores) cannot exceed the number of physical cores (a physical core contains two Vector cores and one Cube core). The number of AIC and AIV cores can be obtained by calling the GetCoreNumAic and GetCoreNumAiv APIs, respectively. When the device resource limit is set, the number of **blockDim** cores cannot exceed the number of physical cores obtained by calling APIs such as GetCoreNumAiv. Otherwise, resources of other streams are preempted, causing the resource limit to become invalid. If the device resource limit feature is used, the value of **blockDim** set for the operator cannot exceed the number of cores returned by core count APIs (such as **GetCoreNum**, **GetCoreNumAic**, and **GetCoreNumAiv**) provided by PlatformAscendC. |

### Returns

**ge::GRAPH_SUCCESS** on success. For details about the definition of **graphStatus**, see ge::graphStatus.

### Constraints

None

### Examples

```cpp
ge::graphStatus Tiling4XXX(TilingContext* context) {
  auto ret = context->SetBlockDim(32);
  // ...
}
```
