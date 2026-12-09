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

## 铁律（防止 Flash 模型幻觉与重复踩坑）
1. **先查环境与历史实验，再动手改代码**：
   - 开始优化某算子前，先调用 `query_experiments(operator=...)` 和 `get_case_leaderboard(operator=...)`，确认哪些思路已成功、哪些已退化/回滚，严禁重复踩坑！
2. **摘要只给定位符，结论必须落到全文或实测**：
   - `search_cann_docs` / `find_api_usage` 返回的 `handle`（本地路径或 `zmd:...`），必须用 `read_document(handle=...)` 读关键原文后再写代码。
   - 对精确 API 名（如 `DataCopyPad`、`SetFlag`、`GatherMask`），优先用 `find_api_usage` 或 `search_cann_docs(..., match="literal")`。
3. **版本与硬件隔离**：
   - 明确传入 `soc="Ascend910B4"`（或当前芯片）和 `cann_version="9.1.0"`，不照搬不兼容芯片（如 910C/950DT）的私有特性。
4. **Roofline + msprof 驱动优化**：
   - 每次拿到耗时或 `msprof` 数据，先调用 `analyze_msprof(...)` 算理论下界 $T_{\min}$ 和达成率，只死磕达成率低、收益高的 case，不要对已达 85%+ 物理带宽上限的点盲目折腾。
5. **每轮实验必写回（含失败与回滚！）**：
   - 每次修改、编译、测完精度与延迟后，必须调用 `record_experiment(...)` 写回 `git_commit`、`hypothesis`、`modification`、`correctness`、`per_shape_results`、`status`（`success`/`failed`/`rolled_back`）和 `failure_reason`。

## CLI 速查（无 MCP 时直接 bash 调用）
```bash
ascend-rag search "DataCopyPad stride gap 对齐" --soc Ascend910B4 --cann 9.1.0
ascend-rag api DataCopyPad --soc Ascend910B4
ascend-rag code "PadV3Grad TilingData" --operator PadV3Grad
ascend-rag patterns "bank conflict" --operator PadV3Grad --bottleneck bank_conflict
ascend-rag errors "EZ9999" --operator PadV3Grad
ascend-rag read "zmd:cannbot-skills/ops/ascendc-api-best-practices/references/api-datacopy"
ascend-rag msprof --operator PadV3Grad --case-name case_17 --actual-us 42.3 --read-bytes 16777216 --write-bytes 16777216 --metrics-json '{"mte2_ratio":0.78,"vec_ratio":0.25,"scalar_ratio":0.41}'
ascend-rag exp-query --operator PadV3Grad
ascend-rag leaderboard PadV3Grad
ascend-rag exp-compare EXP-001 EXP-002
```
