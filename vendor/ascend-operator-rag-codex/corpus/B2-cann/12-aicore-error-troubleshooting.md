# AI Core Error 问题定位思路（故障处理，CANN 商用版 8.0.RC2）

- 来源 URL: https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/developmentguide/maintenref/troubleshooting/troubleshooting_0005.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本（索引文本在"收集 AI Core Error 问题信息—用户手动收集方法"处截断）。

## 故障处理流程

本文主要以开发者在执行推理、训练过程中可能遇到的各类异常故障现象为入口，提供自助式问题定位、问题处理方法，方便开发者快速定位并解决故障，内容包括：**屏幕打印的错误码信息及处理方法**、**一键式日志收集**以及**各类问题定位工具使用**。

**故障处理总体流程主要包括以下过程：收集故障信息、分析故障原因、故障排除**。

- **收集故障信息**：故障信息是故障处理的重要依据，故障处理人员应尽可能多的收集故障信息，包括但不限于日志、环境信息等。
  关于日志信息，一般采用至上而下的日志分析方法，根据业务流程逐步缩小到底层故障现象。
  1. 查看 plog 日志，确认 host 的报错信息，plog 日志路径为：/root/ascend/log/[run|debug]/plog/plog-pid_yyyymmddtttttttt.log。系统默认为 ERROR 级别的日志，如果需要更详细的日志，可以使用 **export ASCEND_GLOBAL_LOG_LEVEL=0** 或者 **export ASCEND_GLOBAL_LOG_LEVEL=1** 开启 DEBUG 或者 INFO 级别的日志。
  2. 查看 device 日志，确认 device 的报错信息。使用 /usr/local/Ascend/driver/tools/**msnpureport** 命令将 device 侧收集日志到 host 侧，然后进行查看。
- **分析故障原因**：从众多可能原因中找出故障原因。通过一定的方法或手段分析、比较各种可能的故障成因，不断排除可能因素，最终确定故障发生的具体原因。
- **故障排除**：根据不同的故障原因清除故障的过程。
- **记录故障处理过程**：故障排除后应记录故障处理要点，给出针对此类故障的防范和改进措施，避免同类故障再次发生。

## AI Core Error 报错现象

用户在执行任务过程中出现 aicore/aivector 执行失败后报错退出，打屏日志错误码为 EZ9999，且日志中包含 "***there is an xx aivec error exception***" 或 "***there is an xx aicore error exception***"；或者 plog 日志中存在报错日志 "***Aicore kernel execute failed***"。

**报错日志解读：**

- **chipId、dieId**：分别表示报错芯片 chipId 及 dieid，可用于判定是否固定 chipId 报错；
- **core id**：表示报错芯片核 id，可用于判定是否在同一个 core 上执行报错；
- **errcode、errorStr**：分别表示 AI Core Error 的报错错误码、错误描述；
- **fault kernel_name/fault kernel info ext**：表示报错 kernel 名字，可用于查看报错算子。异步任务执行场景下，例如连续下发多个算子执行任务，可能会有多个算子报错，错误信息中可能包含多个算子错误，用户需从首报错算子开始排查问题。

## AI Core Error 问题定位思路

1. **准备阶段**，需收集故障信息，包括：CANN 日志文件、exception dump 文件、算子编译信息（*.o 和 *.json）。如何收集故障信息，请参见收集 AI Core Error 问题信息。
2. **排查 RAS 硬件故障**。从 1 中收集的 slog 日志中，在 report/*/slog/dev-os-*id*/[run|debug]/device-os/device-os_*.log 目录下找到发生 AI Core Error 问题附近时间、对应 Device 的系统日志，检查日志中是否存在 "event_id" 关键字，若不存在，则跳转到 3 继续排查；若存在，则查阅对应产品的《健康管理故障定义》并查阅其中的解决方法，典型问题案例请参见 HBM 比特 ECC 故障、icache 数据校验故障。
3. **排查 NPU 硬件故障**。
   从 1 中收集的 Host 应用类日志中，找到发生 AI Core Error 问题附近时间的日志 log/[run|debug]/plog/plog-*pid*_*.log，检查日志中的报错信息是否存在 ECC 相关报错（报错中有 "ECC" 或 "ECC error" 关键字）或者存在多次报错在同一个 chipId 上：
   - 若不存在，则跳转到 4 继续排查；
   - 若存在，则继续使用 ascend-dmi 工具压测 AI Core，若压测异常，则表示已知硬件故障，需联系技术支持更换硬件（典型问题案例请参见 AI Core 硬件故障）；若压测正常，则需要在程序中指定其它 Device，再执行程序看问题是否可以复现，如果复现则跳转 4 继续排查，如果不复现则表示可能为硬件故障，需联系技术支持更换硬件。ascend-dmi 工具需要单独安装，压测 AI Core 的命令中，若打屏报错 **GENERAL_WARN** 或 **EMERGENCY_WARN** 表示可能存在 AI Core 问题。ascend-dmi 工具在 MindX DL 软件包中。
4. **排查软件故障**。
   1. 从 1 中收集的 Host 应用类日志中，找到发生 AI Core Error 问题附近时间的日志 log/[run|debug]/plog/plog-*pid*_*.log，检查日志中是否存在索引类算子 0x800000 的报错，若不存在，则跳转到 4.b 继续排查；若存在，则参考索引类算子索引越界排查算子输入数据问题。典型索引类算子包括 GatherV2、Scatter、GatherElements 等。
   2. 借助 msaicerr 工具分析准备阶段收集的信息，msaicerr 工具输出分析报告（info.txt 文件），将执行 msaicerr 工具的结果数据（包括分析 AI Core Error 问题的最小集信息、分析报告等）提供给技术支持，待进一步分析定位。msaicerr 工具的详细操作请参见使用 msaicerr 工具分析 AI Core Error 问题。

## 收集 AI Core Error 问题信息

定位 AI Core Error 问题时，需提前收集故障信息，支持用户手动收集与工具收集两种方式。用户手动收集方法：创建一个空目录（此处以 aic_err_info 为例），用于承载收集到的 AI Core Error 问题信息……（索引文本在此处截断，完整步骤见来源页面。）
