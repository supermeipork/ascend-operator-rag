# 算子原型定义（OpDef / OP_ADD 注册、InferShape / InferDataType / Tiling 关联，CANN 商用版 8.5）

- 来源 URL: https://www.hiascend.com/doc_center/source/zh/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0062.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页直读请求失败，正文取自昇腾社区文档索引对该页的抓取文本；个别表格与代码段在索引中被截断/折叠，已按索引原文保留并标注。

算子原型主要描述了算子的输入输出、属性等信息以及算子在 AI 处理器上相关实现信息，并关联 tiling 实现等函数。算子原型通过自定义的算子类来承载，该算子类继承自 OpDef 类。完成算子的原型定义等操作后，需要调用 OP_ADD 接口，传入算子类型（自定义算子类的类名），进行算子原型注册。下面是一个简单的 Add 算子原型定义和注册的例子。

```cpp
namespace ops {
class AddCustom : public OpDef {
public:
    AddCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        ...
        // 如下的shape/datatype推导函数仅在算子入图场景使用
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 请替换为实际的昇腾AI处理器型号
        this->AICore().AddConfig("ascendxxx");
        ...
    }
};
OP_ADD(AddCustom);
} // namespace ops
```

- 基于算子原型定义，自定义算子工程可以实现如下自动化能力：
  - 自动生成单算子 API 调用的实现和接口，开发者可以直接使用生成的 API 实现单算子调用。
  - 自动生成图模式场景使用的算子原型定义 REG_OP，开发者可以使用生成的算子原型进行构图、图编译、图执行等操作。
- 注册算子类型后，框架会根据算子类型获取算子注册信息，同时在编译和运行时按照一定的规则匹配算子实现文件名称和 kernel 侧核函数名称。为了保证正确匹配，算子类型、算子实现文件名称和核函数名称需要遵循如下定义规则。通常情况下，开发者只需要保证创建算子工程时原型定义 json 文件中算子类型 op 的参数值为大驼峰命名方式即可，工程创建后自动生成的代码即满足该规则。在手动编写算子原型定义和算子实现文件时需要按照如下规则定义。
  - 算子类型需要采用**大驼峰**的命名方式，即采用大写字符区分不同的语义。
  - 算子实现文件名称、核函数名称需相同，均为算子类型转换为**下划线**命名方式后的值。

## 算子输入/输出/属性定义

算子原型定义描述了算子的输入输出、属性等信息。输入输出支持的 datatype、format 格式的数量需要一致，并保持一一对应的关系。

**表 1 输入输出参数说明（节选）**

| 原型定义 | 参数 | 具体描述 |
| --- | --- | --- |
| Input/Output | ParamType | 参数类型，Option 取值为：OPTIONAL（可选）、REQUIRED（必选）、DYNAMIC（动态输入）。类似于上文中的 Add 样例，其输入输出是必选的。有些算子的输入或者输出个数是动态的，例如 AddN，将 N 个输入 Tensor 累加到一起，输出一个 Tensor；SplitV，将一个 Tensor 在某个轴上，拆分为 N 个 Tensor 输出。有些算子的输入/输出是可选的，例如 BatchNorm 算子，在训练的时候没有均值和方差输入，在推理的时候有均值和方差的输入。 |

- 通过 Follow 接口指定当前输入/输出的 datatype/format/shape 信息与之前定义过的某个输入一致。示例如下：输出"y1" Follow 输入"x1"场景，此时"y1"的 datatype、format 以及 shape 都将会和"x1"保持一致。使用 Follow 接口指定 shape 一致时通常比 shape 推导函数逻辑更加简单，能用 Follow 表达的逻辑，建议使用 Follow 接口，则无需再编写注册 InferShape 函数。
- 原型定义中还包括算子属性信息，例如 ReduceMax 算子的属性 reduceDim 和 isKeepDim 的描述信息（代码片段见来源页面）。

## AI 处理器上相关实现信息

通过 AddConfig 注册算子支持的 AI 处理器型号以及相关的配置信息。AddConfig 接口原型如下：soc 参数表示 AI 处理器型号，aicore_config 表示其他配置信息。

```cpp
void AddConfig(const char *soc);
void AddConfig(const char *soc, OpAICoreConfig &aicore_config);
```

通过该接口注册 AI 处理器型号的样例中，ascendxxx 填写规则请参考算子工程目录下编译配置项文件 CMakePresets.json 中的 ASCEND_COMPUTE_UNIT 字段，该字段取值在使用 msOpGen 创建工程时自动生成。

## 注册 Tiling 实现、Shape 推导等函数

通过 SetInferShape、SetInferDataType、SetTiling 接口来注册对应的 Tiling 实现和 Shape 推导等函数，样例如下。注册的 Tiling 实现等函数由框架侧进行调用，并在调用时传入对应的 Context 上下文，供开发者使用。Tiling 函数的实现方法请参考 Host 侧 Tiling 实现，入图相关的 Shape 推导等函数实现请参考算子入图（GE 图）开发。

```cpp
// 如下的shape/datatype推导函数仅在算子入图场景使用
this->SetInferShape(ge::InferShape);
this->SetInferDataType(ge::InferDataType);
this->AICore()
    .SetTiling(optiling::TilingFunc);
```

## 多硬件平台注册差异化的算子原型

算子类继承基类 OpDef，使用 Input、Output、Attr 等注册算子原型信息，硬件平台支持相同的算子原型的情况下，直接通过 AICore().AddConfig 添加支持的 AI 处理器型号即可；不同的硬件形态算子原型定义不同的情况，可以通过新增 OpAICoreConfig 的方式，针对不同的 AI 处理器型号注册差异化的算子原型。
