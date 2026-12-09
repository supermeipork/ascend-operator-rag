# 算子工程编译（Shape 与 DataType 推导函数实现、算子原型注册，CANN 社区版 8.0.RC2.alpha002）

- 来源 URL: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC2alpha002/devguide/opdevg/ascendcopdevg/atlas_ascendc_10_0051.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本（索引文本在"编译步骤"第 2 步处截断）。

## Shape 与 DataType 推导函数实现

本章节介绍的 Shape 与 DataType 推导函数实现属于可选内容，仅在图模式下相关的调用方式时，需要提供该函数实现。

下面的网络模型经过 infershape 和 data type 推导之后，可以得到推导后的输出 shape 与 dtype 信息。

以 AddCustom 算子为例，InferShape 的实现如下所示。该样例中输出 Tensor 的描述信息与输入 Tensor 的描述信息相同，所以直接将任意一个输入 Tensor 的描述赋给输出 Tensor 即可。

```cpp
namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto inputShape = context->GetInputShape(0);
    auto outputShape = context->GetOutputShape(0);
    *outputShape = *inputShape;
    return GRAPH_SUCCESS;
}
} // namespace ge
```

InferDataType 的实现如下所示。该样例中输出 Tensor 的数据类型与输入 Tensor 的数据类型相同，所以直接将任意一个输入 Tensor 的数据类型赋给输出 Tensor 即可。

```cpp
namespace ge {
static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge
```

## 算子原型注册

算子原型主要描述了算子的输入输出、属性等信息以及算子在 AI 处理器上相关实现信息，并关联上述 Tiling 实现、Shape 推导等函数。下面是一个简单的 Add 算子原型注册的例子。

```cpp
namespace ops {
class AddCustom : public OpDef {
public:
    AddCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        ...
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        // 根据用户的算子调用方式决定需不需要注册
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 请替换为实际的昇腾AI处理器型号
        this->AICore().AddConfig("ascendxxx");
    }
};
OP_ADD(AddCustom);
} // namespace ops
```

### 算子原型定义

算子原型定义描述了算子的输入输出，属性等信息。输入输出支持的数据类型、格式的数量需要保持一致，保持一一对应的关系。例如：

```cpp
.DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
```

### AI 处理器上相关实现信息

通过 AddConfig 注册算子支持的 AI 处理器型号以及相关的配置信息。AddConfig 接口原型如下：

```cpp
void AddConfig(const char *soc);
void AddConfig(const char *soc, OpAICoreConfig &aicore_config);
```

通过该接口注册 AI 处理器型号的样例中，ascendxxx 请替换为实际的 AI 处理器型号。其他 AI Core 配置信息的配置方式请参考 OpAICoreConfig。

### 关联 Tiling 实现、Shape 推导等函数

通过 SetInferShape、SetInferDataType、SetTiling 接口来关联对应的 shape 推导函数和 Tiling 函数，样例如下。

```cpp
this->SetInferShape(ge::InferShape);
this->SetInferDataType(ge::InferDataType);
this->AICore()
    .SetTiling(optiling::TilingFunc);
```

### 多硬件平台注册差异化的算子原型

算子类继承基类 OpDef，使用 Input、Output、Attr 等注册算子原型信息，硬件平台支持相同的算子原型的情况下，直接通过 AICore().AddConfig 添加支持的 AI 处理器型号即可；不同的硬件形态算子原型定义不同的情况，可以通过新增 OpAICoreConfig 的方式，针对不同的 AI 处理器型号注册差异化的算子原型。

## 算子工程编译

算子 kernel 侧和 host 侧实现开发完成后，需要对算子工程进行编译，生成自定义算子安装包 *.run，详细的编译操作包括：

- 编译 Ascend C 算子 kernel 侧代码实现文件 *.cpp，分为源码发布和二进制发布两种方式。
- 编译 Ascend C 算子 host 侧代码实现文件 *.cpp、*.h。
  - 将原型定义和 shape 推导实现编译成算子原型定义动态库 libcust_opsproto_*.so，并生成算子原型对外接口 op_proto.h。

### 编译步骤

1. 修改工程目录下的 **CMakePresets.json** cacheVariables 的配置项，完成工程编译相关配置。
2. 在算子工程目录……（索引文本在此处截断，后续步骤见来源页面。）
