# 单算子调用流程（AscendCL 应用开发，CANN 8.0.0.alpha003）

- 来源 URL: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha003/devguide/appdevg/aclcppdevg/aclcppdevg_000017.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本。

本节介绍调用单算子的两种方式、以及这两种方式下的接口调用流程。

## 数据传输

本节介绍数据传输的相关接口、注意事项。

### 接口调用流程

数据传输的关键接口调用流程如下：

1. **申请内存**。
   - Host 上的内存，可以使用 AscendCL 提供的 aclrtMallocHost 接口申请内存，也可以用 C++ 标准库中的 new、malloc 接口申请内存。
     - aclrtMallocHost 会尝试申请物理地址连续的内存，后续在 Host 与 Device 数据交互时性能更优。调用 aclrtMallocHost 接口后、使用内存前，建议先调用 aclrtMemset 接口初始化内存，清除内存中的随机数。
   - Device 上的内存，使用 AscendCL 提供的 aclrtMalloc 接口申请内存。如果涉及媒体数据处理（例如，图片解码、缩放等）时，需使用 acldvppMalloc 或 hi_mpi_dvpp_malloc 接口申请内存。
2. **将数据读入内存**。由用户自行管理数据读入内存的实现逻辑。
3. 通过内存复制实现**数据传输**。
   数据传输可以通过内存复制的方式实现，分为同步内存复制、异步内存复制：
   - **同步**内存复制：调用 aclrtMemcpy 接口。

   调用同步或异步内存复制接口时，支持多种类型的复制（同步 aclrtMemcpy、异步 aclrtMemcpyAsync，含 Host↔Device、Device↔Device、Host↔Host 等）。

Ascend RC 场景下，不涉及 Host 上的内存申请、Host 内的数据传输、Host 与 Device 之间的数据传输。

如果当前版本支持多种运行形态，在这种场景下，若想实现相同的应用程序可支持在多种形态下运行，申请内存的方式不同，会影响数据传输时调用的接口：

- 若应用程序中区分申请 Host 内存或 Device 内存的接口，例如使用 C++ 标准库的接口或 aclrtMallocHost 接口申请 Host 内存、使用 aclrtMalloc 接口申请 Device 内存时：
  需先调用 aclrtGetRunMode 接口获取软件栈的运行模式，当查询结果为 ACL_HOST，则数据传输时涉及申请 Host 上的内存；当查询结果为 ACL_DEVICE，则数据传输时不涉及申请 Host 上的内存，仅需申请 Device 上的内存。该种方式多一些代码逻辑的判断，不需要由用户处理 Device 上的内存对齐。在 Device 上运行应用的场景，该种方式少一些内存复制的步骤，性能较好。

## 单算子调用方式回顾

- **单算子 API 执行**：基于 C 语言的 API 执行算子，无需提供 IR 定义，直接调用单算子 API 执行下的算子接口即可。该方式下接口形式定义为"两段式接口"：
  先调用第一段接口 acl*Xxx*GetWorkspaceSize，用于计算本次 API 调用过程中需要多少 workspace 内存，获取到本次计算所需的 workspaceSize 后，按照 workspaceSize 申请 NPU 内存，然后调用第二段接口 acl*Xxx* 执行计算。

  当前以单算子 API 执行方式调用的算子包括如下几类：
  - NN 算子：接口前缀为 aclnnXxx，主要覆盖 TensorFlow、PyTorch、MindSpore、ONNX 等框架中深度学习算法相关的计算类型。
  - 融合算子：接口前缀为 aclnnXxx，由多个独立的基础"小算子"融合为"大算子"，大算子在性能或内存收益优于小算子。例如 Flash Attention、通算融合算子（MC2 算子）等。
  - DVPP 算子：接口前缀为 acldvpp*Xxx，提供高性能视频/图片编解码、图像裁剪缩放等预处理 API。

  须知：
  - 调用 NN 和融合算子接口时，会直接调用算子二进制包（Ascend-cann-kernels）中已经编译好的算子，**无需再编译算子**。
  - 调用 DVPP 算子接口时，**无需再编译算子**。

- **单算子模型执行**：基于图 IR 执行算子，先编译算子（例如，使用 ATC 工具将 Ascend IR 定义的单算子描述文件编译成算子 om 模型文件），再调用 AscendCL 接口加载算子模型（例如 aclopSetModelDir 接口），最后调用 AscendCL 接口执行算子（例如 aclopExecuteV2 接口）。

昇腾 AI 处理器对两种单算子调用方式的支持度如下表所示。

| 产品 | 单算子 API 执行 | 单算子模型执行 |
| --- | --- | --- |
| Atlas 200/300/500 推理产品 | x | √ |
| Atlas 200I/500 A2 推理产品 | √（部分支持） | √ |
| Atlas 训练系列产品 | √（部分支持） | √ |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品 | √ | √ |

## 调用 NN/融合算子接口示例代码

本节介绍了单算子 API 执行方式下，NN 算子和融合算子接口的调用和编译运行示例。

### 基本原理

该类算子接口分为两段式，形如：

```c
aclnnStatus aclnnXxxGetWorkspaceSize(const aclTensor *src, ..., aclTensor *out, ..., uint64_t *workspaceSize, aclOpExecutor **executor);
aclnnStatus aclnnXxx(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

先调用第一段接口 aclnn*Xxx*GetWorkspaceSize，用于计算本次 API 调用过程中需要多少 workspace 内存，获取到本次计算所需的 workspaceSize 后，按照 workspaceSize 申请 NPU 内存，然后调用第二段接口 aclnn*Xxx* 执行计算。其中"Xxx"是对应的算子类型，如 Add 算子。
CANN 提供的所有 NN 和融合算子 API 内容具体参见单算子 API 执行。两段式接口的调用流程，请参见单算子 API 执行接口调用流程。

（官方原文随后以 Add 算子为例给出完整示例代码，此处从略，详见来源页面。）
