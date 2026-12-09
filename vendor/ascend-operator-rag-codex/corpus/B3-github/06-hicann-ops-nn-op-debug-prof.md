# ops-nn 官方文档：算子调试调优（docs/zh/debug/op_debug_prof.md）

来源 URL: https://github.com/hicann/ops-nn/blob/master/docs/zh/debug/op_debug_prof.md
抓取日期：2026-12-07
来源类型：GitHub 官方仓库（hicann/ops-nn）

## 调试定位（AI Core 算子）

算子运行过程中，如果出现算子执行失败、精度异常等问题，可以打印各阶段信息，如 Kernel 中间结果，进行问题分析和定位。

### 1、Host 侧日志获取方式

- **plog 获取**：程序执行结束后，默认可在 `$HOME/ascend/log/debug/plog` 下查看，host 日志文件存储路径为 `$HOME/ascend/log/debug/plog/plog-pid_*.log`。
- 开启环境变量 `ASCEND_SLOG_PRINT_TO_STDOUT` 可以将 log 日志直接打屏显示（1：开启打屏，0：关闭打屏）：

  ```bash
  export ASCEND_SLOG_PRINT_TO_STDOUT=1
  ```

- **aclnn 异常错误信息获取**：通过 `aclGetRecentErrMsg` 接口获取 aclnn 接口调用过程中的异常信息：

  ```cpp
  printf("%s", aclGetRecentErrMsg());
  ```

  打印错误信息样例：`[PID:646612] 2026-01-24-11:53:44.671.727 AclNN_Parameter_Error(EZ1001): Expected a proper Tensor but got null for argument addmmTensor.self.`

### 2、Kernel 调试

- **printf**：支持打印 Scalar 类型数据，如整数、字符、布尔型等。例如在 `AddExample<T>::Init` 函数中，紧接 `ubLength_ = tilingData->ubFactor;` 之后添加：

  ```cpp
  // 打印当前核计算的 Block 长度
  AscendC::printf("Tiling blockLength is %lld\n", blockLength_);
  ```

- **DumpTensor**：支持 Dump 指定 Tensor 的内容，同时支持打印自定义附加信息，比如当前行号等：

  ```cpp
  AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
  // 打印 zLocal Tensor 信息
  DumpTensor(zLocal, 0, 128);
  AscendC::DataCopy(outputGMZ[progress * tileLength_], zLocal, tileLength_);
  ```

对于复杂场景的问题定位，比如算子卡死、GM/UB 访问越界等场景，可以采取**单步调试**的方式（msDebug 算子调试工具）。

## 调试定位（AI CPU 算子）

Host 侧日志获取方式同 AI Core 算子。Kernel 调试可通过 **KERNEL_LOG 宏**打印算子执行过程中的日志信息，包括 DEBUG、INFO、WARN、ERROR 级别：

```cpp
KERNEL_LOG_DEBUG(fmt, …)      // fmt 参数表示格式控制字符串
KERNEL_LOG_INFO(fmt, …)
KERNEL_LOG_WARN(fmt, …)
KERNEL_LOG_ERROR(fmt, …)      // 默认打印 ERROR 级别日志
```

如需打印非 ERROR 级别日志，需提前配置环境变量 `ASCEND_GLOBAL_LOG_LEVEL`。打印示例要点：先做空指针检查并以 `KERNEL_LOG_ERROR("Invalid argument")` 报错返回 `kParamInvalid`；再以 `KERNEL_LOG_INFO("Num of elements is %ld", data_size)` 打印输入元素个数等信息。

## 性能调优

算子运行过程中，如果出现执行精度下降、内存占用异常等问题，可通过 **msProf** 性能分析工具分析算子各运行阶段指标数据（如吞吐率、内存占用、耗时等），从而确定问题根源，并针对性地优化。

本章以 `AddExample` 自定义算子为例，介绍算子调优中常用的算子上板性能采集和流水图仿真两种方式。

**适用场景区别：**

- **上板性能采集**：适用于在真实 NPU 硬件上运行算子，快速获取算子整体性能指标（如 Kernel 耗时、Block 数、流水占比等），帮助判断算子是否存在性能问题。
- **流水图仿真**：适用于无 NPU 硬件开发者，或需要深入分析算子内部指令级流水瓶颈，优化指令排布的场景，提供比上板更详细的指令级流水分析。

### 方式一：上板性能采集

前提：完成算子开发和编译后，假设采用 aclnn 接口方式调用，生成的算子可执行文件（`test_aclnn_add_example`）所在目录为本项目 `examples/add_example/examples/build/bin/`。

进入算子可执行文件所在目录，执行：

```bash
msprof op ./test_aclnn_add_example
```

采集结果在 `OPPROF_*` 目录，采集完成后打印信息样例：

```text
Op Name: AddExample_a1532827238e1555db7b997c7bce2928_high_performance_1
Op Type: vector
Task Duration(us): 97.861954
Block Dim: 8
Mix Block Dim:
Device Id: 0
Pid: 2776181
Current Freq: 1800
Rated Freq: 1800
```

其中 Task Duration 是当前算子 Kernel 耗时，Block Dim 是当前算子执行核数。算子各项流水详细指标可关注 `OPPROF_*` 下的 `ArithmeticUtilization` 文件，包含各项流水的占比（cube 及 vector 类型指令耗时和占比）。

### 方式二：仿真流水图采集

- **针对 Ascend 950PR**，可使用 NPU Simulator 仿真工具执行仿真命令，生成仿真数据：

  ```bash
  npusim record ./test_aclnn_add_example -s Ascend950 --gen-report
  ```

  仿真结果在 `npusim_*/report/results/kernel_*/core_*` 目录，流水相关文件为 `trace_core0.json`；在 Chrome 浏览器中输入 `chrome://tracing` 地址，并将生成的指令流水图文件拖到空白处打开。

- **针对 Atlas A2/A3 系列产品**，可使用 msProf 工具执行仿真命令。仿真调优之前需先配置环境变量：

  ```bash
  export LD_LIBRARY_PATH=${INSTALL_DIR}/tools/simulator/Ascendxxxyy/lib:$LD_LIBRARY_PATH
  ```

  （请根据 CANN 软件包实际安装路径和 AI 处理器型号修改。）之后进入算子可执行文件所在目录，执行：

  ```bash
  msprof op simulator --output=$PWD/pipeline_auto --kernel-name "AddExample" ./test_aclnn_add_example
  ```

  采集结果在 `$PWD/pipeline_auto/OPPROF_**` 目录中；流水相关文件路径为 `OPPROF**/simulator/visualize_data.bin`，可借助 MindStudio Insight 工具导入查看。
