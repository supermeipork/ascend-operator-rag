---
name: ascend-op-rag
description: 昇腾 CANN/AscendC 极限算子优化 RAG（融合本地语料 + ZMD Wiki 30+知识库 35,156卡 + Code Graph + 实验记忆库 + 910B4 msprof Roofline 诊断）
whenToUse: 任何昇腾 910B4/910B3/910C 算子开发、AscendC/Triton 极限调优、API 约束核对、编译/EZ报错排查、msprof Roofline 瓶颈诊断或历史实验防回归任务
role: ascend-operator-engineer
enabled: true
---

# Ascend Operator Intelligence RAG 使用纪律

你拥有统一昇腾算子优化 RAG（支持 MCP 工具 `ascend-rag:*` 和 CLI `ascend-rag` 双入口），融合了：
- 本地 1,073 篇算子语料、910B4 硬件基线、19 张精编案例、166 条报错签名、1,780 条历史 benchmark、Code Graph、实时实验记忆库；
- 远端 ZMD Wiki 30+ 官方与社区知识库（35,156+ 知识卡，含 `cannbot`/`cann-docs`/`asc-stl`/`cannbot-skills`/`recipes`/`cann-bench` 等，读卡自动本地持久化缓存）。

## 铁律（第一性原理闭环，防止 Flash 模型幻觉与重复踩坑）
1. **每轮优先调用 `build_optimization_brief`（硬件状态向量 → 零噪作战简报）**：
   - 把 `operator`、`case_name`、`shape`、`dtype`、`actual_us`、`read_bytes`、`write_bytes`、`msprof_metrics` 传给 `build_optimization_brief`，一次拿齐：**实测 910B4 尺寸感知 Roofline 下界 + 历史失败禁忌表 (DO NOT REPEAT) + 跨算子 Motif 因果规则 + Tier-5 CANN 9.2.1 头文件护栏 + 优先级假设**。
2. **用 `lookup_cann_header` 核对真实头文件签名与指令 dtype**：
   - 不靠记忆猜参数单位或 BF16/FP16 支持，直接查本机采自真实 910B4 CANN 9.2.1 的 8,703 条 `__aicore__` API + 2,166 个 struct + `Ascend910B4.ini` intrinsic dtype 表。
3. **摘要只给定位符，结论必须落到全文或实测**：
   - `search_cann_docs` / `find_api_usage` 返回的 `handle`（本地路径或 `zmd:...`），必须用 `read_document(handle=...)` 读关键原文后再写代码。
4. **版本与硬件隔离**：
   - 默认目标为实测环境 `soc="Ascend910B4"` + `cann_version="9.2.1"`，不照搬不兼容芯片（910C/950DT）或旧 CANN 8.x 的失效写法。
5. **每轮实验必写回（含失败与回滚！）**：
   - 每次修改、编译、测完精度与延迟后，必须调用 `record_experiment(...)` 写回 `git_commit`、`hypothesis`、`modification`、`correctness`、`per_shape_results`、`status`（`success`/`failed`/`rolled_back`）和 `failure_reason`。

## CLI 速查（无 MCP 时直接 bash 调用）
```bash
python3 src/ascend_rag/cli.py brief --operator PadV3Grad --case-name case_17 --shape 1x16x18x3840 --dtype fp16 --actual-us 65.0 --read-bytes 16777216 --write-bytes 16777216 --metrics-json '{"bank_conflict_ratio":0.35,"scalar_ratio":0.45}'
python3 src/ascend_rag/cli.py header DataCopyExtParams
python3 src/ascend_rag/cli.py rules --bottleneck bank_conflict
python3 src/ascend_rag/cli.py search "DataCopyPad stride gap 对齐" --soc Ascend910B4 --cann 9.2.1
python3 src/ascend_rag/cli.py api DataCopyPad --soc Ascend910B4
python3 src/ascend_rag/cli.py code "PadV3Grad TilingData" --operator PadV3Grad
python3 src/ascend_rag/cli.py errors "EZ9999" --operator PadV3Grad
python3 src/ascend_rag/cli.py exp-query --operator PadV3Grad
python3 src/ascend_rag/cli.py leaderboard PadV3Grad
```
