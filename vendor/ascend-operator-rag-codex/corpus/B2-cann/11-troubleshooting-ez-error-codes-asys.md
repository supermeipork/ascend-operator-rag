# 故障处理：EZ 类错误码说明与 asys 故障收集工具（EP 模式，CANN 社区版 8.0.RC2.alpha002）

- 来源 URL: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC2alpha002/devguide/maintenref/troubleshooting/troubleshooting_0008.html
- 抓取日期: 2026-12-07
- 抓取说明: 该页为 JS 渲染页，正文取自昇腾社区文档索引对该页的抓取文本（本文件收录与算子运行最相关的 EZ 错误码条目与 asys 工具要点，全量错误码见来源页面所属《故障处理》手册）。

## EZ3003 Unsupported Operator

- **Symptom**: No supported Ops kernel and engine are found for [%s], optype [%s].
- **Possible Cause**: The operator is not supported by the system. Therefore, no hit is found in any operator information library.
- **Solution**:
  1. Check that the OPP component is installed properly.
  2. Submit an issue to request for the support of this operator type.

## EZ9010 Unsupported Operator

- **Symptom**: No parser is registered for Op [%s, optype [%s]].
- **Possible Cause**: No parser is registered for the operator type.
- **Solution**: Submit an issue to request for support at https://gitee.com/ascend.

## EZ1001 AclNN Parameter Error

- **Symptom**: Parameter validation failed. Please check the log.
- **Possible Cause**: N/A
- **Solution**: Check whether the aclnn input param is correct.

## EZ9903 AclNN Runtime Error

- **Symptom**: The error information is not fixed. Check the error information according to the specific prompt.
- **Possible Cause**: N/A
- **Solution**: In this scenario, collect the plog when the fault occurs and locate the fault based on the plog.

## EZ9999 AclNN Inner Error

- **Symptom**: The error information is not fixed. Check the error information according to the specific prompt.
- **Possible Cause**: N/A
- **Solution**:
  1. Check whether the CANN package is correct.
  2. Check whether the environment variable is correct.

## E*9*** Inner Error

E*9*** 表示系统内部错误码，请根据报错信息进行问题排查。如果问题仍然存在，请联系技术支持。您可以获取日志后联系技术支持。（系统内部错误码全表见来源页面。）

## asys 工具功能及约束

### 功能介绍

为提高系统故障维测效率，提供**故障收集工具 asys** 一键式收集故障信息，支持故障信息收集、业务复跑+故障信息收集、健康检查等功能。

### 业务复跑+故障信息收集

业务复跑默认开启算子编译文件、GE dump 图和 TF Adapter dump 图收集功能。本工具内部会通过环境变量 NPU_COLLECT_PATH 指定的路径来收集 dump 图及算子编译 .o 文件，不需要用户指定 NPU_COLLECT_PATH 环境变量值，该场景下，收集的是 L1 exception dump 信息。

asys 工具启动时，环境变量默认使用配置文件里的配置值，但如果复跑任务脚本中设置了这些环境变量为其它值，则会发生环境变量覆盖，以复跑任务脚本中设置的值为准。因此，可能造成收集到的维测信息不满足定位需求。

收集结果目录中包含 `ops` 子目录：算子编译信息，包括算子编译 *.o 和 *.json 文件、算子编译过程信息、自定义算子配置信息等。

健康检查命令示例：

```
asys health [-d=device_id]
```
