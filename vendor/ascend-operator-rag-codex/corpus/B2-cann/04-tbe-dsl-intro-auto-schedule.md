# DSL 简介（TBE DSL 算子开发，含 Auto Schedule 机制，CANN 商用版 8.0.RC3）

- 来源 URL: https://www.hiascend.com/document/detail/zh/canncommercial/80RC3/developmentguide/opdevg/tbeaicpudevg/atlasopdev_10_0032.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本（索引文本在"算子实现流程—计算实现"一节中段截断）。

## 基于 msopgen 工具

CANN 开发套件包中提供了自定义算子工程生成工具 msopgen，可基于算子原型定义输出算子开发相关交付件，包括算子代码实现文件、算子适配插件、算子原型定义、算子信息库定义以及工程编译配置文件。

TensorFlow 的原型定义文件（.txt）可用于生成 TensorFlow、Caffe、PyTorch 框架的算子工程。

## DSL 功能描述

为了方便开发者进行自定义算子开发，TBE（Tensor Boost Engine）提供了一套计算接口供开发者用于组装算子的计算逻辑，这套计算接口称之为 DSL（Domain-Specific Language）。基于 DSL 开发的算子，可以直接使用 TBE 提供的 Auto Schedule 机制，自动完成调度过程，省去最复杂的调度编写过程。

### DSL 功能框架

1. 开发者调用 TBE 提供的 DSL 接口进行计算逻辑的描述，指明算子的计算方法和步骤。
2. 计算逻辑开发完成后，开发者可调用 Auto Schedule 接口，启动自动调度，自动调度时 TBE 会根据计算类型自动选择合适的调度模板，完成数据切块和数据流向的划分，确保在硬件执行上达到最优。
3. Auto Schedule 调度完成后，会生成类似于 TVM 的 IR（Intermediate Representation）的中间表示。
4. 编译优化（Pass）会对算子生成的 IR 进行编译优化，优化的方式有双缓冲（Double Buffer）、流水线（Pipeline）同步、内存分配管理、指令映射、分块适配矩阵计算单元等。

### DSL 计算接口介绍

TBE DSL 提供的计算接口主要涵盖向量运算，包括 Math、NN、Reduce、卷积、矩阵计算等接口。详细的接口介绍请参见 TBE DSL API。

## Auto Schedule 介绍

算子的计算逻辑实现完后，如果要让计算逻辑在硬件中执行，还需要考虑如下问题：

- 计算指令在硬件中按照什么顺序执行？
- 数据如何在硬件内存中存储？

Schedule（调度）就是为了解决如上问题，通过调整计算逻辑、优化计算过程，使得计算更加高效，并保证计算过程中占用的硬件存储空间不会超过上限。

TBE DSL 提供了 Auto Schedule 机制，以上 Schedule 操作无需用户关注。用户通过组合 DSL 接口表达算子的计算逻辑后，直接调用 Auto Schedule 接口即可实现自动调度，完成数据切块和数据流向的划分。Auto Schedule 机制是 TBE 底层的默认 Schedule 调优机制，开发者无法在算子开发代码过程中进行控制。

Auto Schedule 的总体流程（以 `tbe.dsl.auto_schedule` 接口为例）：

1. 调用 Auto Schedule 接口的时候，就是传递了一个 compute 的语法树，TBE 中每一个 compute 语句在进行编译的时候都会被加上 tag_scope 标志（编译过程中对抽象语法树 AST 的每一个 compute 语句添加 tag_scope）。
2. 根据 scope 标识，识别出对应 pattern，TBE 当前支持的 pattern 类型有：elewise、reduce、segment、concat、conv、depthwise、pooling2d 等。TBE 会按照 pattern 规则对 AST 进行切分，例如最简单的一条 pattern 规则是 elewise 可以和其他的 pattern 连在一起，reduce、segment、concat 不能在一个 AST 子图内。
3. 完成 AST 子图切分后，TBE 会创建并初始化 Schedule 对象。
4. Schedule 执行过程中首先找到 AST 子图的边界，然后对每一个子图根据其 pattern 选择一个合适的 Schedule 模板进行调度。调度过程主要包括数据流管理、tiling 以及指令映射等。

## 入门示例

使用 TBE DSL 进行算子开发，开发者只需要关注算子本身计算逻辑，无需关注调度策略，开发方式简单便捷。

以 Add 算子为例（实现两个数据相加）：数学表达式为 `y = x1 + x2`。

算子分析要点：

1. 计算过程只涉及加法操作，查看 TBE DSL API，初分析可使用 `tbe.dsl.vadd(lhs, rhs)` 接口实现 x+y。
2. 由于 `tbe.dsl.vadd(lhs, rhs)` 接口要求两个输入 tensor 的 shape 需要相同，所以需要首先获取两个输入 tensor 中较大的 shape 值，然后调用 `tbe.dsl.broadcast(var, shape, output_dtype=None)` 接口将入参广播成指定的 shape 大小。

示例代码骨架：

```python
with tvm.target.cce():
    schedule = dsl.auto_schedule(res)
...
dsl.build(schedule, config)
```

## 算子实现流程

基于 TBE DSL 进行算子开发时，由于算子调度依赖 Auto Schedule 机制，算子开发层面无法直接控制，因此开发者基于 TBE DSL 算子开发时只需要重点关注算子的计算过程的实现，同时在计算过程中可以通过一些方式进行算子精度和性能的提升。

基于 TBE DSL 方式实现算子的流程：

1. **算子分析**：在开发算子代码之前需要分析算子的数学表达式，输入、输出以及计算逻辑的实现，明确需要调用的 TBE DSL 接口。若是使用的第三方开源网络，网络中有昇腾 AI 处理器不支持的算子，可以根据第三方开源网站中的算子实现进行分析，推理出算子的数学表达式。若 TBE DSL 接口无法满足算子实现的要求，请考虑使用 TIK 开发方式。
2. **计算实现**：进行算子计算逻辑的实现，包含依赖 python 模块的导入，接口的声明，参数的初始化及校验、计算过程的描述。其中算子实现文件中一般包含两个模块：算子接口函数与 compute 函数，其中算子接口函数负责输入 tensor 的初始化及参数校验，compute 函数负责计算逻辑描述。（索引文本在此处截断，后续步骤见来源页面。）
