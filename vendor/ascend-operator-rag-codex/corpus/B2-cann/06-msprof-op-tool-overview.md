# 工具概述 — 算子调优（msProf）（CANN 社区版 8.3.RC1.alpha003，开发工具）

- 来源 URL: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha003/devaids/optool/atlasopdev_16_0082.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本；参数表在索引中较长，此处保留关键参数与全部性能指标组说明。

msProf 工具用于采集和分析运行在**昇腾 AI 处理器**上算子的关键性能指标，用户可根据输出的性能数据，快速定位算子的软、硬件性能瓶颈，提升算子性能的分析效率。

当前支持基于不同运行模式（上板或仿真）和不同文件形式（可执行文件或算子二进制 **.o** 文件）进行性能数据的采集和自动解析。

msProf 工具的使用依赖 CANN 包中的 msopprof 可执行文件，该文件中的接口使用和 msprof op 一致，该文件为 CANN 包自带，无需单独安装。

## 功能特性

算子调优工具使用请参考工具使用，通过 MindStudio Insight 展示计算内存热力图、Roofline 瓶颈分析图、Cache 热力图、通算流水图（通算融合算子）、指令流水图、算子代码热点图、内存通路吞吐率波形图以及性能数据文件等单算子调优能力。

说明：

- 通过键盘输入"CTRL+C"后，算子执行将会被停止，工具会根据当前已有信息生成性能数据文件。若不需要生成该文件，可再次键盘输入"CTRL+C"指令。

## msprof op 模式

登录运行环境，使用 `msprof op <可选参数> app [arguments]` 格式调用。命令示例如下：

```
msprof op --output=$HOME/projects/output $HOME/projects/MyApp/out/main blockdim 1
```

其中 `--output` 为可选参数，`$HOME/projects/MyApp/out/main` 为使用的 app，`blockdim 1` 为用户 app 的可选参数。

### --aic-metrics 参数

使能算子性能指标的采集能力和算子采集能力指标：

- **算子性能指标采集**：ArithmeticUtilization、L2Cache、Memory、MemoryL0、MemoryUB、PipeUtilization、ResourceConflictRatio 和 Default，可选其中的一项或多项性能指标，选多项时用英文逗号隔开，例如：`--aic-metrics=Memory,MemoryL0`。
  默认使能 **Default**，采集以下性能指标（ArithmeticUtilization、L2Cache、Memory、MemoryL0、MemoryUB、PipeUtilization、ResourceConflictRatio）。例如：`--aic-metrics=Default`。
- **KernelScale（算子 Kernel 侧指定代码段范围内的性能指标采集）**：需先配置 `--aic-metrics=KernelScale`，然后选其中的一项或多项算子性能指标，选多项时用英文逗号隔开，例如：`--aic-metrics=KernelScale,Memory,MemoryL0`。默认选择全部算子性能指标进行采集，例如：`--aic-metrics=KernelScale`。
  说明：指定代码段范围时，需要在算子 Kernel 侧对应的代码段前后进行设置，具体设置请参见《Ascend C 算子开发接口》的 MetricsProfStart 和 MetricsProfStop 接口。仅 Atlas A3 训练系列产品/Atlas A3 推理系列产品和 Atlas A2 训练系列产品/Atlas A2 推理系列产品支持该功能。
- **Roofline**：使能生成 Roofline 瓶颈分析图，并通过 MindStudio Insight 进行可视化呈现，例如：`--aic-metrics=Roofline`。
- **TimelineDetail**：使能生成指令流水图和算子代码热点图，并进行可视化呈现，例如：`--aic-metrics=TimelineDetail`。若要使能此功能，需要参考 msprof op simulator 配置进行配置。组合示例：`msprof op --aic-metrics=TimelineDetail,Default`。
- **Occupancy**：使能生成核间负载分析图，并通过 MindStudio Insight 进行可视化呈现，例如：`--aic-metrics=Occupancy`。各物理核之间，会针对耗时、数据吞吐量及 Cache 命中率分别进行对比，若最大值和最小值的差距大于 10%，则说明负载不均衡，命令行界面会给出相应的调优建议。

### msprof op simulator 模式参数

| 可选参数 | 描述 | 是否必选 |
| --- | --- | --- |
| --aic-metrics | 使能算子性能指标采集。支持 PipeUtilization（默认采集）、ResourceConflictRatio（默认采集）、PMSampling 等采集项 | — |

- **PipeUtilization**（默认采集）：计算单元和搬运单元指令耗时占比，且为必选项。例如：`--aic-metrics=PipeUtilization`。当配置 `--aic-metrics=PipeUtilization` 时，关闭 ResourceConflictRatio。
- **ResourceConflictRatio**（默认采集）：资源冲突占比。
  - Atlas A3 训练系列产品/Atlas A3 推理系列产品和 Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件展示为 SET_FLAG/WAIT_FLAG 指令。
  - Atlas 推理系列产品展示为 set_event/wait_event 指令。
- **PMSampling**：使能内存通路吞吐率波形图，并进行可视化呈现，例如：`--aic-metrics=PMSampling`。说明：`--core-id` 设置对 PMSampling 参数不生效。

（其余参数如 --output、--kernel-name、--launch-count、--core-id 等请参见来源页面完整参数表。）
