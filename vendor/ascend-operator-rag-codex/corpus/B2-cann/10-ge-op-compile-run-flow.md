# 算子编译运行流程（GE 图编译/运行、融合与算子选择，《算子开发指南》CANN 商用版 6.3.RC1）

- 来源 URL: https://www.hiascend.com/doc_center/source/zh/canncommercial/63RC1/operatordev/operatordevg/atlasopdev_10_0013.html
- 抓取日期: 2026-12-07
- 说明: 正文经静态镜像页直读获取（图示以文字说明替代）。

## 算子编译运行逻辑架构

一个完整的 CANN 算子包含四部分：算子原型定义、对应开源框架的算子适配插件、算子信息库定义和算子实现。

算子开发完成后在昇腾 AI 处理器硬件平台上的编译运行架构分为编译逻辑架构与运行逻辑架构。其中，Framework Adapter 只有在基于原始框架网络（例如 TensorFlow/PyTorch 等）进行训练时使用，将模型迁移到 CANN 平台。

| 开发交付件 | 说明 |
| --- | --- |
| 算子原型库 | 算子调用入口，算子原型定义规定了在昇腾 AI 处理器上可运行算子的约束，主要体现算子的数学含义，包含定义算子输入、输出、属性和取值范围，基本参数的校验和 shape 的推导。网络运行时，GE 会调用算子原型库的校验接口进行基本参数的校验，校验通过后，会根据原型库中的推导函数推导每个节点的输出 shape 与 dtype，进行输出 tensor 的静态内存的分配。注意：算子原型定义不区分算子类型（TBE 或者 AI CPU），是昇腾 AI 处理器中可运行算子的全局约束。 |
| 算子实现 | 描述算子的计算功能。针对 TBE 算子，为 python 文件，包含算子的计算实现及 Schedule 实现。针对 AI CPU 算子，为 C++ 文件，包含算子类的定义以及算子的计算实现。 |
| 算子信息库 | 算子信息库区分了 TBE 算子信息库与 AI CPU 算子信息库，描述的是对应的算子实现文件的实现规格，也就是对应算子在昇腾 AI 处理器上实现的限制，包括算子的输入输出 dtype、format 以及输入 shape 信息。网络运行时，图编译器会根据算子信息库匹配到具体的算子实现。 |
| 算子适配插件 | 基于第三方框架（TensorFlow/Caffe）进行自定义算子开发的场景，开发人员完成自定义算子的实现代码后，需要进行适配插件的开发，将基于第三方框架的算子映射成适昇腾 AI 处理器的算子。基于第三方框架的网络运行时，首先会加载并调用算子适配插件信息，将第三方框架网络中的算子进行解析并映射成昇腾 AI 处理器中的算子。注意：如果不需要将算子融入到原始网络中，无需开发算子适配插件。 |

若存在相同 OpType 的 TBE 算子与 AI CPU 算子，Graph Engine 会优先匹配 TBE 算子进行执行。

## 算子编译流程

### TBE 算子编译流程

1. 将开源框架网络模型下发给 Graph Engine。若基于 Tensorflow 或者 Pytorch 框架进行在线训练，首先会调用 TF Adapter 或者 PT Adapter 适配接口生成对应框架的原始网络模型，然后下发给 Graph Engine；若原始网络框架为 MindSpore，则直接将原始网络模型下发给 Graph Engine；若使用 AscendCL 应用进行模型推理，则直接将原始网络模型下发给 Graph Engine。注：网络模型的拓扑图后续简称为图。
2. Graph Engine 调用算子插件，将原始网络模型中的算子映射为适配昇腾 AI 处理器的算子，从而将原始开源框架图解析为适配昇腾 AI 处理器的图。若原始网络框架为 MindSpore，在 MindSpore 侧已经进行了算子的解析映射，所以在 Graph Engine 中无需再次调用插件进行解析。
3. 调用算子原型库校验接口进行基本参数的校验，校验通过后，会根据原型库中的推导函数推导每个节点的输出 shape 与 dtype，进行输出 tensor 的静态内存的分配。
4. Graph Engine 向 FE 发送图优化请求，并将图下发给 FE。FE 匹配融合规则进行图融合，并进行算子选择，选择优先级最高的算子类型进行算子匹配（默认自定义算子优先级最高），最后将优化后的整图返回给 Graph Engine。
5. Graph Engine 根据图中数据将图拆分为子图并下发给 FE。FE 首先在子图内部插入转换算子，然后按照当前子图流程进行 TBE 算子预编译，对 TBE 算子进行 UB 融合（算子可以在 UB 中根据 UB 融合规则自动与其他算子的计算进行组装），并根据算子信息库中算子信息找到算子实现，将其编译成算子 kernel（算子的 *.o 与 *.json），最后将优化后子图返回给 Graph Engine。
6. Graph Engine 将子图进行合并，并对合并后的整图进一步优化。
7. Graph Engine 进行图编译，包含内存分配、流资源分配等，并向 FE 发送 tasking 请求，FE 返回算子的 taskinfo 信息给 Graph Engine，图编译完成后生成适配昇腾 AI 处理器的模型。

### AI CPU 算子编译流程

1. 将开源框架网络模型下发给 Graph Engine（同 TBE 流程第 1 步）。
2. Graph Engine 调用算子插件，将原始网络模型中的算子映射为适配昇腾 AI 处理器的算子，从而将原始开源框架图解析为适配昇腾 AI 处理器的图（MindSpore 场景无需再次解析，理由同上）。
3. 调用算子原型库校验接口进行基本参数的校验，校验通过后，会根据原型库中的推导函数推导每个节点的输出 shape 与 dtype，进行输出 tensor 的静态内存的分配。
4. Graph Engine 向整图下发给 AI CPU Engine，AI CPU Engine 读取算子信息库，匹配算子支持的 format，并将 format 返回给 GE。
5. Graph Engine 根据图中数据将图拆分为子图并下发给 AI CPU Engine，AI CPU Engine 进行子图优化，并将优化后子图返回给 GE。
6. Graph Engine 将子图进行合并，并对合并后的整图进一步优化。
7. Graph Engine 进行图编译，包含内存分配、流资源分配等，并向 AI CPU Engine 发送 genTask 请求，AI CPU Engine 返回算子的 taskinfo 信息给 Graph Engine，图编译完成之后生成适配昇腾 AI 处理器的模型。

## 算子运行流程

### TBE 算子运行流程

1. Graph Engine 加载编译好的模型，并下发算子执行请求。
2. Runtime 将对应的 task 请求下发给 Task Schedule。
3. Task Schedule 进行 task 调度，调用算子计算接口。
4. 算子在 AI Core 上执行。

### AI CPU 算子运行流程

1. Graph Engine 下发算子执行请求。
2. Runtime 将对应的 task 请求下发给 AI CPU Schedule。
3. AI CPU Schedule 进行 task 调度，调用算子计算接口。
4. AI CPU 算子库解析并实例化算子实现，并执行 Compute 函数完成算子执行。
