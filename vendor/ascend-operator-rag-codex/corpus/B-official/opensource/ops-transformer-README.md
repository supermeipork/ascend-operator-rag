# ops-transformer 仓库 README（CANN Transformer 类大模型计算进阶算子库）

- 来源（官方仓）: https://gitcode.com/cann/ops-transformer
- 来源（抓取镜像）: https://github.com/hicann/ops-transformer
- 抓取日期: 2026-12-07

---

# ops-transformer

## 🔥Latest News

- [2026/08] 仓内集成 pre-commit 代码检查框架，配置后 `git commit` 时自动检查并修复格式问题。
- [2026/07] A5上新支持算子 quant_flash_attn（Dense Attention全量化场景专用），experimental目录新增同名算子支持A5的MxFP4全量化；chunk_gated_delta_rule 算子支持A5；A5新增DSV4 dense训练阶段TopK筛选反向算子 dense_lightning_indexer_grad_kl_loss、dense_lightning_indexer_softmax_lse；mc2新支持算子 engram_fetch_grad。
- [2026/06] A5上新增支持 sparse_flash_mla、mixed_quant_sparse_flash_mla 以及对应的metadata算子，用于DSV4场景稀疏Attention计算。新增 lightning_indexer_v2、quant_lightning_indexer_v2 以及对应的metadata算子，用于DSV4场景TopK筛选。A5新增DSV4 sparse训练阶段Attention反向算子 sparse_flash_mla_grad、sparse_lightning_indexer_kl_loss_grad；mc2新支持算子 engram_fetch、engram_fetch_wait。
- [2026/05] fused_infer_attention_score 算子A5上支持MxFP8全量化；A5上新支持算子 flash_attn，Dense Attention非量化场景专用。
- [2026/04] mc2新支持算子 mega_moe。
- [2026/03] recurrent_gated_delta_rule 算子支持A5。
- [2026/02] 新支持算子 mhc_post、mhc_pre、mhc_res。
- [2026/01] 新支持算子 grouped_matmul `<<<>>>` 调用示例，方便用户自定义使用。
- [2026/01] 新支持算子 fused_floyd_attention、fused_floyd_attention_grad、matmul_allto_all。
- [2025/12] 新增 QuickStart，指导新手零基础入门算子项目部署（支持Docker环境）、算子开发和贡献流程。
- [2025/12] 优化指南类文档，聚焦算子开发指南，明确最小交付件和关键示例代码，针对Ascend/samples仓算子提供迁移本项目的指导。
- [2025/12] 支持transformer类onnx算子插件，包括 NPUMultiHeadAttention、NPUMoeComputeExpertTokens 等。
- [2025/12] 新支持算子 kv_rms_norm_rope_cache、attention_update、attention_worker_scheduler、gather_pa_kv_cache、kv_quant_sparse_flash_attention、lightning_indexer_grad、mla_preprocess、mla_preprocess_v2、grouped_matmul_swiglu_quant_v2、attention_to_ffn、ffn_to_attention。
- [2025/12] 开源算子支持 NPU Simulator 仿真工具开发调试。
- [2025/12] 开源算子支持 Ascend 950PR&950DT系列产品/KirinX90系列产品。
- [2025/11] 新支持算子 kv_quant_sparse_flash_attention、lightning_indexer、quant_lightning_indexer、sparse_flash_attention。
- [2025/11] 新支持示例算子 rope_matrix 和 all_gather_add。
- [2025/11] 新增算子开发工程模板 NpuOpsTransformerExt，无缝集成PyTorch张量操作，支持自动微分和GPU/NPU统一接口。
- [2025/10] 新增 experimental 目录，完善贡献指南，支持开发者调试并贡献自定义算子。
- [2025/09] ops-transformer项目首次上线，开源算子支持Atlas A2/A3系列产品。

## 🚀概述

ops-transformer是 CANN（Compute Architecture for Neural Networks）算子库中提供transformer类大模型计算的进阶算子库，包括attention类、moe类、mc2类等，覆盖各类attention、MoE计算、通算融合等场景。

仓库顶层目录（master 分支）：attention、ffn、gmm、mamba、mc2、moe、posembedding、engram、mhc、common、examples、experimental、tests、torch_extension、docs 等。

## 📌版本配套

本项目源码会跟随CANN软件版本发布，关于CANN软件版本与本项目标签的对应关系请参阅 release 仓库中的相应版本说明。

请注意，为确保您的源码定制开发顺利进行，请选择配套的CANN版本与Gitcode标签源码，使用master分支可能存在版本不匹配的风险。

## 🛠️环境准备

环境部署是体验本项目能力的前提，请先完成NPU驱动、CANN包安装等，确保环境正常。

## ⬇️源码下载

环境准备好后，下载与CANN版本配套的分支源码，通用命令如下，${tag_version}替换为分支标签名。以9.0.0分支源码下载为例：

```
# 通用命令：git clone -b ${tag_version} https://atomgit.com/cann/ops-transformer.git
git clone -b 9.0.0 https://atomgit.com/cann/ops-transformer.git
```

> 说明：若环境中已存在配套分支源码，可跳过本步骤，例如CANNLab默认已提供最新版本CANN对应的源码。

## 📖学习教程

- 快速入门：从零开始快速体验项目核心基础能力，涵盖源码编译、算子调用、开发与调试等操作。
- 进阶教程：如需深入了解项目编译部署、算子调用、开发、调试调优等能力，请查阅文档中心获取详细指引。

## 📘样例实践

如需学习算子领域高性能实战案例，可参考 cann-samples Performance目录。

| 算子分类 | 样例算子 | 说明 |
| --- | --- | --- |
| attention | full_quant_fused_infer_attention_score_story | 围绕FIA（Fused Infer Attention Score）算子提供per-block全量化实现示例，包含输入数据生成、算子执行与结果校验流程。 |
| mc2 | moe_dispatch_and_combine_story | 围绕moe dispatch/combine通信算子给出性能优化实践，包含构建运行命令、测试数据生成与精度校验流程。 |
| moe | moe_init_routing_story | 介绍MoeInitRoutingV3算子的完整性能优化实践。包括多核并行、内存带宽优化、核内流水线排布、SIMT编程、硬件特性适配等优化策略，从理论分析到代码实践的端到端调优指南。 |

## 💬相关信息

- 目录结构
- 算子索引
- aclnn接口索引
- torch接口索引
- 贡献指南（CONTRIBUTING.md）
- 安全声明
- 许可证
- 所属SIG

---

PS：本项目功能和文档正在持续更新和完善中，欢迎您关注最新版本。

- 问题反馈：通过GitCode提交问题。
- 社区互动：通过GitCode参与交流。
- 技术专栏：通过GitCode获取技术文章，如系列化教程、优秀实践等。
