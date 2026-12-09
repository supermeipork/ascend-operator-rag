# Ascend/samples：算子目录现状与 Custom operator sample 索引补充

来源 URL: https://github.com/Ascend/samples
抓取日期：2026-12-07
来源类型：GitHub 官方仓库（Ascend/samples）
抓取说明：本文件记录抓取时点该仓库与算子开发相关的实际状态，含目录实查结果，避免与已收集的旧版索引重复。

## 仓库概况

Ascend/samples 是基于 AscendCL API 的样例仓库：Ascend Computing Language (AscendCL) 提供 C 语言 API，用于开发深度神经网络应用，涵盖设备管理、上下文管理、流管理、内存管理、模型加载与执行、算子加载与执行、媒体数据处理等。仓库根目录包含 `best_practices`、`common`、`cplusplus`、`docs`、`growthpath`、`inference`、`operator`、`python`、`st`、`training` 等目录，许可证为 Apache-2.0。

根 README 的版本说明：当前分支样例适配 CANN 版本 >= 5.1.RC2.alpha006；历史版本通过 tag（如 v0.7.0 对应 5.1.RC2.alpha005 等）从 Gitee 获取。

## 根 README 中的 Custom operator sample 条目

根 README 的 "Version and Product Support per Sample" 表中列有：

| Sample Name | Language | Product | Description |
| --- | --- | --- | --- |
| Custom operator sample | c++ | >=5.0.4 | Custom operator operation verification, including Add operator / batchnorm operator / conv2d operator / lstm operator / matmul operator / reshape operator, etc. |

即官方索引层面对自定义算子样例的描述仍停留在该条目：Add、batchnorm、conv2d、lstm、matmul、reshape 等算子的运行验证。

## operator 目录实查结果（2026-12-07）

对 GitHub 侧 `Ascend/samples` 的 `operator/` 目录逐级打开核查：

- `operator/` 下只有两个子目录：`op_implementation` 与 `op_using`。
- `operator/op_implementation/` 下**只有一个 `.keep` 占位文件**，没有实际样例工程或 README。

结论：GitHub 侧 Ascend/samples 的新版 `operator/` 目录目前是占位状态，AscendC 自定义算子示例的实际内容不在该目录下。可用的 AscendC 示例主线在 hicann/cann-samples（见本语料 B3-github 的 cann-samples 系列文件）；Ascend/samples 根 README 的 Custom operator sample 条目对应的是其旧有 C++ 样例体系（cplusplus 目录下按 API 层级组织的自定义算子样例），引用时应注意区分新旧两套目录。

## 其他根目录信息

- Sample Deployment：按对应样例的 README 文件部署和运行样例。
- Documentation：相关文档见 Ascend Documentation（hiascend.com）。
- Contribution：欢迎贡献，详见仓库 Contribution Wiki。
