# 单算子调用基础知识（AscendCL 应用开发，CANN 8.1.RC1.alpha002）

- 来源 URL: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1alpha002/devguide/appdevg/aclcppdevg/aclcppdevg_000015.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本；个别表格在索引中被折叠，已按索引原文保留。

本节介绍基于 AscendCL 接口调用单个算子的使用场景、开发流程等。

## 单算子调用的使用场景

AscendCL 提供了单算子调用的方式，直接通过 AscendCL 接口加载并执行单个算子，省去模型构建、训练的过程，相对轻量级，又可以使用昇腾 AI 处理器的算力。

## 单算子调用与模型推理的差别

- **共同点**：
  - 不管是模型推理，还是单算子调用，**都需要** AscendCL 初始化和去初始化、运行管理资源申请和释放。
  - 不管是模型推理，还是单算子调用，**都涉及**执行的步骤，但是要注意，两者执行是调用不同的 AscendCL 接口。

## 单算子调用功能开发流程

1. **准备环境**。
2. **创建代码目录**。在开发应用前，您需要先创建目录，存放代码文件、编译脚本、测试图片数据、模型文件等。示例如下：

   ```
   ├App名称
   ├── op_model              // 该目录下存放编译算子的算子描述文件
   │   ├── xxx.json
   ...
   ```

3. **（可选）编译算子**。若基于"单算子 API 执行"方式调用算子，则无需编译算子。
   若基于"单算子模型执行"方式调用算子，则需编译算子，编译算子有以下两种方式：
   - 使用 ATC 工具编译算子生成 om 模型文件：需要先构造 *.json 格式单算子描述文件（描述算子的输入、输出及属性等信息），借助 ATC 工具，将单算子描述文件编译成 om 模型文件；再分别调用 AscendCL 接口加载 om 模型文件、执行算子。关于 ATC 工具的使用说明，请参见《ATC 离线模型编译工具用户指南》。
   - 也可以调用 AscendCL 提供的编译算子接口：直接调用 AscendCL 接口编译、执行算子。
4. **开发应用**。依赖的头文件和库文件的说明请参见调用接口依赖的头文件和库文件说明。单算子调用的流程请参见单算子调用流程及相关的示例代码。
5. **编译运行应用**，请参见应用编译&运行。

## 单算子调用流程

本节介绍调用单算子的两种方式、以及这两种方式下的接口调用流程。
开发应用时，如果涉及执行单个算子，请先参见 AscendCL 接口调用流程了解整体流程，再查看本节中的流程说明。
系统支持的算子请参见《AOL 算子加速库接口参考》中的"CANN 算子规格说明"。
对于系统不支持的算子，用户需先参见《Ascend C 算子开发指南》完成自定义算子开发。

### 单算子调用方式：单算子模型执行、单算子 API 执行

- **单算子 API 执行**：**基于 C 语言的 API 执行算子**，**无需提供 IR（Intermediate Representation）定义**，直接调用单算子 API 执行下的算子接口即可。该方式下接口形式定义为"两段式接口"，形如：

  ```c
  aclnnStatus aclxxXxxGetWorkspaceSize(const aclTensor *src, ..., aclTensor *out, ..., uint64_t *workspaceSize, aclOpExecutor **executor);
  aclnnStatus aclxxXxx(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
  ```

  必须先调用第一段接口 acl*xxXxx*GetWorkspaceSize，用于计算本次 API 调用过程中需要多少 workspace 内存，获取到本次计算所需的 workspaceSize 后，按照 workspaceSize 申请 NPU 内存，然后调用第二段接口 acl*xxXxx* 执行计算。其中"acl*xx*"表示算子接口前缀，如 aclnn；而"Xxx"表示对应的算子类型，如 Add 算子。

  当前支持以单算子 API 执行方式调用的算子包括如下几类：
  - NN 算子：Neural Network 算子，CANN 内置的基础算子，接口前缀为 **aclnnXxx**，主要覆盖 TensorFlow、PyTorch、MindSpore、ONNX 等框架中深度学习算法相关的计算类型，例如常见的 Softmax、MatMul、Convolution 等。
  - 融合算子：CANN 内置的融合算子，接口前缀为 **aclnnXxx**，由多个独立的基础"小算子"（如向量 Vector、矩阵 Cube 等）融合成"大算子"，多个小算子功能与大算子功能等价，而大算子在性能或内存收益优于小算子。例如常见的 Flash Attention、通算融合算子（简称 MC2 算子）等。
  - DVPP 算子：Digital Vision Pre-Processing 算子，接口前缀为 **acldvpp*Xxx***，提供高性能视频/图片编解码、图像裁剪缩放等预处理 API。
  - 调用 NN 和融合算子接口时，会直接调用算子二进制包（Ascend-cann-kernels）中已经编译好的算子，**无需再编译算子**。算子二进制包的安装请参见《CANN 软件安装指南》。

- **单算子模型执行**：**基于图 IR 执行算子**，先编译算子（例如，使用 ATC 工具将 Ascend IR 定义的单算子描述文件编译成算子 om 模型文件），再调用 AscendCL 接口加载算子模型（例如 aclopSetModelDir 接口），最后调用 AscendCL 接口执行算子（例如 aclopExecuteV2 接口）。
