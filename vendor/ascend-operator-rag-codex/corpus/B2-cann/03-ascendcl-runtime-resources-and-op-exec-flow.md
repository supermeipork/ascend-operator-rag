# AscendCL 初始化、运行管理资源申请与释放、单算子 API 执行接口调用流程（CANN 商用版 8.0.RC3）

- 来源 URL: https://www.hiascend.com/document/detail/zh/canncommercial/80RC3/developmentguide/appdevg/aclcppdevg/aclcppdevg_000013.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本（索引文本在"单算子模型执行接口调用流程"中段截断）。

## AscendCL 初始化

您必须调用 aclInit 接口**初始化** AscendCL，配置文件内容为 json 格式。调用接口后，需增加异常处理的分支，并记录报错日志、提示日志。

## 运行管理资源申请与释放

本节介绍运行管理资源包括哪些、如何申请&释放这些资源。

### 基本原理

您需要按顺序依次**申请** Device、Stream 等运行管理资源，确保可以使用这些资源执行运算、管理任务。所有数据处理都结束后，需要按顺序依次**释放** Stream、Device 等运行管理资源。

其中，创建 Stream 的方式分为隐式创建和显式创建，其**适用场景**有所不同：

- **隐式**创建 Stream：适合简单、无复杂交互逻辑的应用，但缺点在于，在多线程编程中，每个线程都使用默认 Stream，默认 Stream 中任务的执行顺序取决于操作系统线程调度的顺序。
- **显式**创建 Stream：**推荐显式**，适合大型、复杂交互逻辑的应用，且便于提高程序的可读性、可维护性。

Stream 使用方式：

- 单 Stream：整个开发的过程中使用同一个 Stream。对于同一个 Stream 中的异步任务，AscendCL 会按照应用程序中任务的顺序执行任务，确保异步任务执行的顺序。
- 关于多线程、多 Stream 的场景请参见 Stream 管理。

### 运行管理资源申请流程

申请运行管理资源时，需按顺序依次申请：Device、Stream：

1. 调用 aclrtSetDevice 接口指定用于运算的 Device（也支持在 AscendCL 初始化时配置默认计算设备，请参见 aclInit 接口处的说明），同时该接口也会隐式创建默认 Context、默认 Stream，但：
   - 一个 Device 对应一个默认 Context，默认 Context 不能通过 aclrtDestroyContext 接口来释放。
   - 一个 Device 对应一个默认 Stream，默认 Stream 不能通过 aclrtDestroyStream 接口来释放。
   - 默认 Context、默认 Stream，是在调用 aclrtResetDevice 接口后自动释放。
2. 若使用默认 Stream 作为接口入参时，直接传 NULL；若不使用默认 Stream，可调用 aclrtCreateStream 接口显式创建 Stream。
3. （可选）调用 aclrtGetRunMode 接口获取软件栈的运行模式，根据运行模式来判断后续的内存申请接口调用逻辑。
   如果查询结果为 ACL_HOST，则数据传输时涉及申请 Host 上的内存。
   如果查询结果为 ACL_DEVICE，则数据传输时仅需申请 Device 上的内存。

### 运行管理资源释放流程

按与申请相反的顺序释放：先释放显式创建的 Stream（aclrtDestroyStream），再调用 aclrtResetDevice 释放 Device（默认 Context、默认 Stream 随之自动释放）。

### 示例代码

```cpp
// 初始化变量
int32_t deviceId = 0;
aclrtStream stream;
extern bool g_isDevice;
// =====运行管理资源申请=====
// 指定运算的Device
aclError ret = aclrtSetDevice(deviceId);
// 显式创建一个Stream
// 用于维护一些异步操作的执行顺序，确保按照应用程序中的代码调用顺序执行任务
ret = aclrtCreateStream(&stream);
...
// =====运行管理资源释放=====
ret = aclrtDestroyStream(stream);
ret = aclrtResetDevice(deviceId);
```

## 单算子 API 执行接口调用流程

关键接口的说明如下：

1. **AscendCL 初始化**。调用 aclInit 接口实现初始化 AscendCL。
2. **运行管理资源申请**。依次申请运行管理资源，具体流程请参见运行管理资源申请与释放。
3. **数据内存申请和传输**。
   1. 调用 aclrtMalloc 接口申请 Device 上的内存，存放待执行算子的输入、输出数据。
   2. 调用 aclCreateTensor、aclCreateIntArray 等接口构造算子的输入、输出数据，如 aclTensor、aclIntArray 等，详细接口请参见单算子 API 执行。
      如果需要将 Host 上数据传输到 Device，则需要调用 aclrtMemcpy 接口（同步接口）或 aclrtMemcpyAsync 接口（异步接口）通过内存复制的方式实现数据传输。
4. **计算 workspace 并执行算子**。
   1. 调用 acl*xxXxx*GetWorkspaceSize 接口获取算子入参，并计算该算子执行时需要的 workspace 大小。
   2. 调用 aclrtMalloc 接口，根据 workspace 大小申请 Device 侧内存。
   3. 调用 acl*xxXxx* 接口执行计算并得到结果。
5. 调用 aclrtSynchronizeStream 接口**阻塞应用运行**，直到指定 Stream 中的所有任务都完成。
6. 调用 aclrtFree 接口**释放内存**。如果需要将 Device 上的算子执行结果数据传输到 Host，则需要调用 aclrtMemcpy 接口（同步接口）或 aclrtMemcpyAsync 接口（异步接口）通过内存复制的方式实现数据传输，然后再释放内存。
7. **运行管理资源释放**。
   1. 调用 aclDestroyTensor、aclDestroyIntArray 等接口释放算子的输入、输出，相关接口请参见单算子 API 执行。
   2. 所有数据释放后，需要依次释放运行管理资源，具体流程请参见运行管理资源申请与释放。
8. **AscendCL 去初始化**。调用 aclFinalize 接口实现 AscendCL 去初始化。

## 单算子模型执行接口调用流程

（索引原文要点）调用 aclopLoad 接口，从内存中加载单算子模型数据，由用户管理内存。单算子模型数据是指"单算子编译成 *.om 文件后，再将 om 文件读取到内存中"的数据。流程中同样包含调用 aclrtMalloc 接口申请 Device 上的内存存放算子输入、输出数据、通过 aclrtMemcpy/aclrtMemcpyAsync 进行 Host↔Device 数据传输等步骤（索引文本在此处截断，完整流程见来源页面）。
