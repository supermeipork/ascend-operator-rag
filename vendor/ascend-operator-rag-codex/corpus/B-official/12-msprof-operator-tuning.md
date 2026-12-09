# msProf 算子调优工具（工具概述与使用前准备）

- 来源： https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/devaids/optool/atlasopdev_16_0083.html （使用前准备，含工具概述）；同内容另见 CANN 8.0.0.alpha002《工具概述-msProf》atlasopdev_16_0082
- 文档版本： CANN 社区版 9.0.0-beta.2（算子开发工具 / 算子调优）
- 抓取日期： 2026-12-07
- 抓取说明： 该页为 JS 渲染页，正文经昇腾社区文档索引获取，内容与原页一致。

## 工具简介

msprof 性能分析工具（msProf）用于采集和分析运行在**昇腾 AI 处理器**上算子的关键性能指标，用户可根据输出的性能数据，快速定位算子的软、硬件性能瓶颈，提升算子性能分析的效率。

当前支持基于不同运行模式（上板或仿真）和不同文件形式（可执行文件或算子二进制 .o 文件）进行性能数据的采集和自动解析。

说明：

- msProf 工具的使用依赖 CANN 包中的 msopprof 可执行文件，该文件中的接口使用和 msprof op 一致，该文件为 CANN 包自带，无需单独安装。
- msProf 工具不支持多线程算子的检测。
- msProf 工具的仿真功能需要运行在 0 卡上。若修改可见卡号，则会导致仿真失败。
- msProf 工具的上板功能配置为 --aic-metrics=TimelineDetail 时，会启用仿真功能。此时，若修改可见卡号，会导致上板和仿真都报错。

## 功能特性

算子调优工具使用请参考工具使用，通过 MindStudio Insight 展示计算内存热力图、Roofline 瓶颈分析图、Cache 热力图、通算流水图（通算融合算子）、指令流水图、算子代码热点图、内存通路吞吐率波形图以及性能数据文件等单算子调优能力。

**表1 msProf 工具功能**

| 功能 | 具体描述 |
| --- | --- |
| 算子上板调优 | 算子性能数据 block 级采集（提供每个核的数据）。采集七类性能指标数据，包括 ArithmeticUtilization、PipeUtilization、Memory、MemoryL0、MemoryUB、ResourceConflictRatio 以及 L2Cache 等。 |
| 算子仿真调优 | 生成并展示仿真性能数据流水图。查看仿真性能数据代码行和指令耗时。支持仿真性能数据指令与代码行映射。生成热点图。 |

- 通过键盘输入“CTRL+C”后，算子执行将会被停止，工具会根据当前已有信息生成性能数据文件。若不需要生成该文件，可再次键盘输入“CTRL+C”指令。
- 若未指定 --output 参数，需确保群组和其他组的用户不具备当前路径的上一级目录的写入权限。

## 命令汇总

- **msprof op 模式**：登录运行环境，使用 `msprof op [可选参数] app [arguments]` 格式调用。具体命令示例如下：

  ```bash
  msprof op --output=$HOME/projects/output $HOME/projects/MyApp/out/main blockdim 1
  # --output为可选参数，$HOME/projects/MyApp/out/main为使用的app，blockdim 1为用户app的可选参数
  ```

- **msprof op simulator 模式**：登录运行环境，使用 msprof op simulator 开启算子仿真调优功能，并配合使用仿真可选参数和用户待调优程序进行调优。命令示例如下：

  ```bash
  msprof op simulator --soc-version=Ascendxxxyy --output=/home/projects/output /home/projects/MyApp/out/main blockdim 1
  # --output为可选参数，/home/projects/MyApp/out/main为使用的app，blockdim 1为用户app的可选参数，xxxyy为用户实际使用的具体芯片类型
  ```

**msprof op 可选参数（节选，CANN 8.0.0 版工具概述）**

| 可选参数 | 描述 | 是否必选 |
| --- | --- | --- |
| --application | 建议使用 `msprof op [msprof op参数] ./app` 进行拉取，其中 app 为指定的可执行文件，如果 app 未指定路径，默认为使用当前路径。 | 是，指定的可执行文件和 --config 二选一 |
| --config | 配置为输入算子编译得到的二进制文件 *.o，可配置为绝对路径或者相对路径。进行算子上板或者仿真调优之前，可通过以下两种方式获取算子二进制 *.o 文件：参考运行验证算子工程，获取 NPU 侧可执行文件 ascendc_kernels_bbit，并从用户的可执行文件中提取 *.o 文件；参考算子编译部署，算子编译时会自动生成 *.o 文件。 | （与可执行文件二选一） |
| --kernel-name | 指定要采集的算子名称，支持使用算子名前缀进行模糊匹配。如果不指定，则只对程序运行过程中调度的第一个算子进行采集。 | 否 |
| --launch-count | 设置可以采集算子的最大数量，默认值为 1，取值范围为 1~100 之间的整数。 | 否 |
| --launch-skip-before-match | 用于设置不需要采集数据的算子数量，从第一个算子开始到指定数目的算子不进行采集，仅对指定数目之后的算子开始采集。无论 --launch-skip-before-match 参数是否命中 kernel-name 中指定的算子，该项的计数都会增加，且不采集该算子。该参数的取值范围为 0~1000 之间的整数。 | 否 |
| --aic-metrics | 使能算子性能指标的采集能力和算子采集能力指标。使能算子性能指标的采集能力（ArithmeticUtilization、L2Cache、Memory、MemoryL0、MemoryUB、PipeUtilization、ResourceConflictRatio 和 Default），可选其中的一项或多项性能指标，选多项时用英文逗号隔开，例如：**--aic-metrics=Memory,MemoryL0**。默认使能 Default，采集以下性能指标（ArithmeticUtilization、L2Cache、Memory、MemoryL0、MemoryUB、PipeUtilization、ResourceConflictRatio）。使能算子 Kernel 侧指定代码段范围内的性能指标采集（KernelScale）：需先配置 --aic-metrics=KernelScale，然后选其中的一项或多项算子性能指标；指定代码段范围时，需要在算子 Kernel 侧对应的代码段前后设置 MetricsProfStart 和 MetricsProfStop 接口；仅 Atlas A2 训练系列产品支持该功能。Roofline：使能生成 Roofline 分析图，并通过 MindStudio Insight 进行可视化呈现，例如：--aic-metrics=Roofline。TimelineDetail：使能生成指令流水图和算子代码热点图，进行可视化呈现。 | 否 |

### msprof op 分段调优原则

1. 使用 --launch-skip-before-match 命令筛选算子调优范围。
2. 在步骤一的基础上，使用 --mstx 命令筛选算子调优范围。
3. 在步骤二的基础上，使用 --kernel-name 命令筛选算子调优范围。
4. 在步骤三的基础上，使用 --aic-metrics 命令筛选算子调优数据的采集项。

## 工具路径

**msprof** 工具安装在 Ascend-cann-toolkit 开发套件包中，工具保存路径为 ${INSTALL_DIR}/tools/profiler/bin。若完成了环境准备章节中的环境变量配置，可无需切换目录直接执行 msprof 命令。

## 环境准备（使用前准备要点）

- 算子代码的编译选项需添加 -g。当前不支持 -O0 编译选项。
  - 编辑算子工程 op_kernel 目录下的 CMakeLists.txt 文件，可参考算子工程创建：

    ```cmake
    add_ops_compile_options(ALL OPTIONS -g)
    ```

  - 编辑样例工程目录下的“cmake/npu/CMakeLists.txt”文件：

    ```cmake
    target_compile_options(${smoke_testcase}_npu PRIVATE -g -std=c++17)
    ```

- 进行算子上板或者仿真调优之前，需要获取 NPU 侧可执行文件或算子二进制 .o 文件。可参考《Ascend C 算子开发指南》中的相关章节，完成 npu 模式下（又分为 npu_simulator 仿真或 npu_onboard 上板）的一键式编译运行，并获取 NPU 侧可执行文件 *<kernel_name>*_npu。
- 由于仿真器不支持多设备，如果调用算子的应用程序 main.cpp 或其他代码文件中配置使用了设备号 deviceid，需要修改为 0。

### 仿真调优的环境配置

使用 msprof op simulator 功能时，需要先配置 LD_LIBRARY_PATH 环境变量来指定仿真器类型：

```bash
export LD_LIBRARY_PATH=${INSTALL_DIR}/tools/simulator/Ascendxxxyy/lib:$LD_LIBRARY_PATH
# ${INSTALL_DIR}请替换为CANN软件安装后文件存储路径。例如，若安装的Ascend-cann-toolkit软件包，则安装后文件存储路径为：$HOME/Ascend/ascend-toolkit/latest。
```

支持如下调用算子的场景：

- Kernel 直调：核函数运行验证的场景。需先配置好前置条件，然后执行以下命令：

  ```bash
  export LD_LIBRARY_PATH=${INSTALL_DIR}/tools/simulator/Ascendxxxyy/lib:$LD_LIBRARY_PATH  # xxxyy为用户实际使用的具体芯片类型
  msprof op simulator ./main  # main为用户算子程序名称，包含待调优算子的程序名
  ```

  对核函数运行验证方式调用的算子，若该算子已在上板运行模式下，但用户又需要对其进行仿真调优，可通过以下操作：在任意目录下，创建一个指向 libruntime_camodel.so 的软连接，名称为 libruntime.so，并将该路径加入 LD_LIBRARY_PATH：

  ```bash
  ln -s /{simulator_path}/lib/libruntime_camodel.so /{so_path}/libruntime.so
  # 例如，若使用root用户默认路径安装CANN包，simulator_path为/usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascendxxxyy
  export LD_LIBRARY_PATH={so_path}:$LD_LIBRARY_PATH
  ```

- 通过 AscendCL 单算子调用：单算子 API 执行的场景，命令形式同上（`msprof op simulator ./main`）。
- 第三方框架算子调用：PyTorch 框架的场景：

  ```bash
  export LD_LIBRARY_PATH=${INSTALL_DIR}/tools/simulator/Ascendxxxyy/lib:$LD_LIBRARY_PATH  # xxxyy为用户实际使用的具体芯片类型
  msprof op simulator python a.py  # a.py为程序名称，包含待调优算子的程序名
  ```

其他配置说明：

- msProf 工具的仿真功能仅支持单卡场景，无法仿真多卡场景，代码中也只能设置 0 卡。若修改可见卡号，则会导致仿真失败。
- msProf 工具使用 --config 模式进行算子仿真调优之前，需执行命令配置环境变量（详见原页）。
- 若要实现 Cache 热力图跳转功能，需要在编译算子时添加 -g 编译选项，并使能 --aic-metrics 参数的 Source 选项。
- Atlas A3/A2 训练及推理系列产品的仿真器在运行过程中，当仿真 blockdim 大于物理核数时，仿真器可能会报错，可以通过配置 pem_config_cloud.toml 文件中的 core_ostd_num 参数解决。pem_config_cloud.toml 文件的路径为 ${INSTALL_DIR}/tools/simulator/Ascendxxxyy/lib/pem_config_cloud.toml。
- 8.0.RC2 及后续版本的 CANN 支持了 Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件仿真器的配置线程提速以及 L2Cache 仿真增强，可以通过配置 Ascendxxxyy_model.toml 实现仿真器多线程提速，该文件路径为 ${INSTALL_DIR}/tools/simulator/Ascendxxxyy/lib/Ascendxxxyy_model.toml。
- 在 Atlas 推理系列产品上使用 msProf 工具对 PyTorch 脚本的算子进行仿真调优时，仅支持基于 Kernels 算子包调用方式。
- Triton 算子调用场景不适用于 Atlas 推理系列产品；模板库场景仅适用于 Atlas A2 训练系列产品/Atlas A2 推理系列产品。

## 工具使用

msProf 工具包含 msprof op 和 msprof op simulator 两种使用方式，协助用户定位算子内存、算子代码以及算子指令的异常，实现全方位的算子调优。

### msprof op

1. 登录运行环境，使用 `msprof op [可选参数] app [arguments]` 格式开启算子上板调优。
2. 通过以下两种方式执行算子调优：
   - 基于可执行文件，以 *add_custom_npu* 为例：

     ```bash
     msprof op ./add_custom_npu
     msprof op --aic-metrics=<select_metrics> --output=./output_data ./add_custom_npu
     ```

   - 基于输入算子二进制文件 *.o 的配置文件 .json（参见 json 配置文件说明）。
3. 命令完成后，会在默认路径或指定的“--output”目录下生成以“OPPROF_{timestamp}_XXX”命名的文件夹，在“--aic-metrics”全部开启时包含各性能指标数据文件，可通过 MindStudio Insight 进行可视化分析。

### msprof op simulator

算子调优工具支持仿真环境下的性能数据采集和自动解析。登录运行环境，使用 msprof op simulator 开启算子仿真调优功能，并配合使用仿真可选参数和用户待调优程序（app [arguments]）进行调优。若用户仅需关注部分算子性能时，可在 Atlas 推理系列产品和 Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件的单核内调用 TRACE_START 和 TRACE_STOP 接口，并在编译配置文件中添加 -DASCENDC_TRACE_ON，然后才能生成该范围内的流水图信息。
