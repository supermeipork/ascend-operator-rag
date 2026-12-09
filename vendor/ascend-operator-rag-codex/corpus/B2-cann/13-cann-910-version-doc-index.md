# CANN 9.1.0 版本特性与文档总览（CANN 社区版 9.1.0 文档首页，英文版）

- 来源 URL: https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/index/index.html
- 抓取日期: 2026-12-07
- 说明: 正文经静态镜像页直读获取；此页为 CANN 9.1.0 社区版文档入口页，给出版本关键特性与全量文档目录，是查找配套文档（版本说明、算子库、工具、参考文档）的入口。中文版文档首页位于 CANN 社区版 9.1.0-beta.1 文档中心（document/detail），目录结构与本页一致。

Compute Architecture for Neural Networks (CANN) is designed for AI tasks on Ascend hardware. It supports AI frameworks such as MindSpore, PyTorch, and TensorFlow. Boosting the performance of AI processors and programming, CANN offers ready-to-use APIs for different uses, allowing you to quickly create AI applications and services with Ascend.

## Key Features of CANN 9.1.0

- Added support for Ascend 950DT, providing higher bandwidth in training and decoding inference tasks.
- Added core operators such as SMLA and mHC based on Atlas A2, Atlas A3, and Ascend 950 products. Adapted to open-source models such as DeepSeek V4, Qwen 3.6, Kimi-K2.6, and GLM 5.2.
- Released operator development documentation for beginners, intermediate users, and advanced developers.
- Based on Ascend 950 products, SHMEM now supports AI Cores directly issuing MTE/UDMA/RDMA data transfers, enabling UB and RoCE communication, and provides matching programming APIs.
- Based on Ascend 950 products, CATLASS now supports Tile components and provides a full set of MxFP8/MxFP4 quantization templates and sample libraries.
- The operator precision standard is open-sourced. The precision of floating-point compute operators can now be determined using hybrid tolerance metrics.

## CANN Documentation（文档目录）

View CANN documents by workflow, function, API, and more.

**Table 1 Release and Installation**: What's New; Release Notes; Quick Installation; Software Installation; Ascend Product Models.

**Table 2 Learning and Tutorials**: CANN-learning-hub; CANN-samples.

**Table 3 Programming Languages**: Ascend C Programming Guide; CATLASS Programming Guide; PyPTO Operator Development; Graph Development.

**Table 4 Compiler**: BiSheng Compiler; PTO Virtual Instruction Set; AscendNPU IR.

**Table 5 API references**: Header and Library Files; Ascend C APIs; PyPTO APIs; Operator Library APIs; Runtime APIs; GE APIs.

**Table 6 Operator libraries**: ops-math; ops-cv; ops-nn; ops-transformer.

**Table 7 Communication libraries**: Huawei Collective Communication Library (HCCL); SHMEM; HIXL Unilateral Communication Library; Communication Operator Development.

**Table 8 Acceleration libraries**: Signal Processing Boost (SiP); DVPP Media Acceleration Library; Ascend Transformer Boost (ATB).

**Table 9 Debugging and analysis tools**: OpDev Tools; op_compiler; msProbe; msProf; msMemScope; msTransplant; Ascend Tensor Compiler (ATC); Ascend Optimization Engine (AOE); HCCL Performance Tester; Ascend Model Compression Toolkit (AMCT).

**Table 10 References**: Troubleshooting; Log Reference; Environment Variables; Graph Fusion and UB Fusion Patterns; AI Framework Operator List; Basic Data Structures and APIs; Version-related Documents; Glossary.

**Table 11 More**: Application Development; Feature Vector Search; RPing Development; TBE & AI CPU Operator Development; LLM DataDist Development; DataFlow Development; ISP Image Tuning.

## 与算子开发最相关的入口（中文版文档中心对应栏目）

据 CANN 社区版 9.1.0-beta.1 文档首页，文档按如下栏目组织：版本说明（CANN 的版本配套关系及版本特性变更等信息）、昇腾产品形态说明、环境准备、编程指南（Ascend C 算子开发、通信算子开发、应用开发、图开发等）、API（Ascend C API、Runtime 运行时 API、算子库、HCCL 集合通信库、HIXL 单边通信库、ATB 加速库、SiP 加速库、DVPP 媒体加速库等）、开发工具（算子开发工具：msKPP、msOpGen、msOpST、msSanitizer、msDebug 和 msProf 等的使用指导；算子编译工具；ATC 离线模型编译工具；AOE 调优工具等）、编译器（毕昇编译器）、基础数据结构和接口、版本参考文档（CANN 产品通信矩阵），以及 TBE&AI CPU 算子开发、LLM DataDist 开发等其他栏目。
