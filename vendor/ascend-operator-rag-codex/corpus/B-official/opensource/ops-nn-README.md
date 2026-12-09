# ops-nn 仓库 README（CANN 神经网络类计算算子库）

- 来源（官方仓）: https://gitcode.com/cann/ops-nn
- 来源（抓取镜像）: https://github.com/hicann/ops-nn
- 抓取日期: 2026-12-07

---

# ops-nn

## 🔥Latest News

- [2026/08] 新增torch_extension框架，通过JIT编译桥接PyTorch接口与ACLNN算子库，支持单算子独立编译与打包。
- [2026/08] 新支持算子 SituGlu、SituGluGrad 与 SituMxQuant。
- [2026/05] 优化kernel编译配置项，减少simplified_key和ascendc_config配置文件。
- [2026/05] 引入ops-tensor，基于分层结构优化Cube类算子，减少偏移量计算和简化指令参数。
- [2026/05] 发布生态算子的精度验收标准。
- [2026/03] 开源算子支持下一代芯片：Ascend950PR。
- [2026/03] 新增 `<<<>>>` 的算子开发样例。
- [2026/03] 低bit类算子和融合算子支持更多数据类型：fp8/mxfp8/hifp8/mxfp4等，并支持pertensor/perchannel/pertoken/pergroup/perblock等不同量化和组合方式：全量化融合算子 quant_batch_matmul_v4，伪量化融合算子 weight_quant_batch_matmul_v2。
- [2026/03] 支持SIMD/SIMT新同构编程算子实现：MapIndex、ScatterSub。
- [2026/01] 新增 QuickStart，指导新手零基础入门算子项目部署（支持Docker环境）、算子开发和贡献流程。
- [2025/12] 开源算子支持Ascend 950PR&950DT系列产品/KirinX90，可以通过 NPU Simulator 仿真工具开发调试；优化指南类文档，聚焦算子开发指南，明确最小交付件和关键示例代码，针对Ascend/samples仓算子提供迁移本项目的指导；新支持稀疏4:2量化matmul算子，针对稀疏矩阵开启硬件加速能力。
- [2025/11] 新支持算子 index_fill、masked_scatter、scatter、tf_scatter_add、fused_cross_entropy_loss_with_max_sum。
- [2025/10] 新增experimental目录，完善贡献指南，支持开发者调试并贡献自定义算子。
- [2025/09] ops-nn项目首次上线，开源算子支持Atlas A2/A3系列产品。

## 🚀概述

ops-nn是 CANN（Compute Architecture for Neural Networks）算子库中提供神经网络计算能力的高阶算子库，包括matmul类、activation类等算子。

仓库顶层目录（master 分支）：activation、conv、foreach、hash、index、loss、matmul、norm、optim、pooling、quant、rnn、vfusion、common、examples、experimental、tests、torch_extension、docs 等。

## 📌版本配套

本项目源码会跟随CANN软件版本发布，关于CANN软件版本与本项目标签的对应关系请参阅 release 仓库中的相应版本说明。

请注意，为确保您的源码定制开发顺利进行，请选择配套的CANN版本与Gitcode标签源码，使用master分支可能存在版本不匹配的风险。

## 🛠️环境准备

环境部署是体验本项目能力的前提，请先完成NPU驱动、CANN包安装等，确保环境正常。

## ⬇️源码下载

环境准备好后，下载与CANN版本配套的分支源码，通用命令如下，${tag_version}替换为分支标签名。以9.0.0分支源码下载为例：

```
# 通用命令：git clone -b ${tag_version} https://gitcode.com/cann/ops-nn.git
git clone -b 9.0.0 https://gitcode.com/cann/ops-nn.git
```

> 说明：若环境中已存在配套分支源码，可跳过本步骤，例如CANNLab默认已提供最新版本CANN对应的源码。

## 📖学习教程

- 快速入门：从零开始快速体验项目核心基础能力，涵盖源码编译、算子调用、开发与调试等操作。
- 进阶教程：如需深入了解项目编译部署、算子调用、开发、调试调优等能力，请查阅文档中心获取详细指引。

## 💬相关信息

- 目录结构（docs/仓库目录结构说明）
- 贡献指南（CONTRIBUTING.md）
- 安全声明
- 许可证
- 所属SIG
- committer列表

---

PS：本项目功能和文档正在持续更新和完善中，欢迎您关注最新版本。

- 问题反馈：通过GitCode提交问题。
- 社区互动：通过GitCode参与交流。
- 技术专栏：通过GitCode获取技术文章，如系列化教程、优秀实践等。
