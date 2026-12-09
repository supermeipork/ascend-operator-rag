# Ascend Operator Intelligence RAG v2.0 (`ascend-operator-rag`)

基于**第一性原理**构建、并在真实 **Ascend 910B4 + CANN 9.2.1** 硬件上完成实机物理标定与头文件真值采集的昇腾极限算子优化 RAG 系统。

整合三大知识源 + 五大核心引擎：
1. **Tier-5 可执行真值层（直接采自真实 910B4 + CANN 9.2.1）**
   - `corpus/hardware_baselines/cann-9.2.1-api-truth.json`：**2,188 个官方 AscendC 头文件**解析出的 **8,703 条 `__aicore__` API 声明 + 2,166 个 Struct/Class 定义 + 263 个 Enum**；
   - `corpus/hardware_baselines/Ascend910B4.ini`：官方硅片硬件规格（20 AIC / 40 AIV / 192KB UB / 96MB L2 / 16 Bank-Group 512B 周期 / 全量 `Intrinsic_*` dtype 支持表）；
   - `corpus/hardware_baselines/ascend910b4-empirical-calibration.json`：**实机 910B4 标定物理曲线**（冷 L2 AI Core 有效 HBM 带宽峰值 **527.93 GB/s**、大 Copy **584.25 GB/s**、热 L2 **670.20 GB/s**、Cube FP16 **235.08 TFLOPS**、排队纯设备向量底线 **1.58 us**、分尺寸实测带宽曲线）。
2. **本地算子实证库（内置 `vendor/ascend-operator-rag-codex/`）**
   - 1,073 篇 Markdown 语料、19 张精编案例、166 条错误签名、1,780 条历史逐 Shape benchmark、Code Knowledge Graph。
3. **ZMD Wiki 30+ 知识库联邦 + 离线精选核心卡**
   - 离线内置 50 张最高信噪比 AscendC 调优/API/Bank/流水线卡（`corpus/zmd_curated/`）+ 在线并发联邦 `https://wiki.zhongmengdong.tech/`（30 源 / 35,156 卡，读卡自动本地持久化缓存）。

---

## 第一性原理核心能力（v2.0）

| 能力 | 工具 / 入口 | 解决什么根因 |
|---|---|---|
| **硬件状态向量 → 零噪作战简报** | `build_optimization_brief` / `POST /api/brief` / `cli.py brief` | 把 `Roofline 物理锚点 + 历史失败禁忌表 (DO NOT REPEAT) + 跨算子 Motif 因果规则 + Tier-5 CANN 9.2.1 头文件护栏 + 优先级假设` 压缩成 ~2k token 高密度决策简报 |
| **尺寸感知实测 Roofline** | `analyze_msprof` / `POST /api/msprof/analyze` / `cli.py msprof` | 按真实读写字节数在实测 910B4 曲线上对数线性插值算 $T_{\min}$（区分 `cold_l2` vs `warm_l2`），杜绝用 910B3 纸面带宽误判达成率 |
| **Tier-5 CANN 头文件真值检索** | `lookup_cann_header` / `GET /api/header` / `cli.py header` | 直接核对 CANN 9.2.1 头文件真实函数重载、结构体字段与 `Ascend910B4.ini` 指令 dtype 支持，消灭 API 幻觉 |
| **条件因果规则卡 & 跨算子 Motif 迁移** | `match_causal_rules` / `GET /api/rules` / `cli.py rules` | 按 `<Precondition, Motif, Bottleneck, Action, Pitfall>` 匹配规则，实现跨算子策略迁移 |
| **结构化实验记忆 & 反事实禁忌库** | `record_experiment` / `query_experiments` / `compare_experiments` / `get_case_leaderboard` | 记录每轮成败与回滚原因、逐 Shape 对比回归点、维护 50 测评点逐点冠军榜 |
| **五路混合检索 + Code Graph** | `search_cann_docs` / `search_ascend_code` / `find_api_usage` / `search_errors` / `read_document` | FTS5/BM25 + 384 维向量 + 结构化 SQL 过滤 + Code Graph + 硬件/CANN 兼容与证据分级重排 |

---

## 快速开始（任意 Linux / 910B4 机器）

```bash
git clone https://github.com/supermeipork/ascend-operator-rag.git
cd ascend-operator-rag
pip install numpy requests PyYAML

# 1. 构建统一 SQLite 索引（FTS5 + 向量 + Code Graph + Tier-5 CANN 9.2.1 头文件 + 因果规则 + 历史实验库）
python3 src/ascend_rag/cli.py ingest --rebuild

# 2. 运行端到端 10 项测试 + 50 题 RAG 量化评测（Recall@5 / Recall@10 / MRR）
python3 tests/test_rag_eval.py
python3 tests/eval_rag_metrics.py
```

## Agent 调用接口（全部保留在 `integrations/`，按需自行接入）

- **MCP Server（18 个专业工具）**：
  - stdio：`python3 src/ascend_rag/mcp_server.py`
  - Streamable HTTP + REST + OpenAPI 3.1：`python3 src/ascend_rag/cli.py serve --host 127.0.0.1 --port 8765`（MCP 端点 `POST /mcp`）
- **DSH (`dsh`)**：`integrations/dsh/cordis.patch.stdio.yml` / `cordis.patch.http.yml` + Skill `integrations/dsh/ascend-op-rag.md`
- **Pi (`pi`)**：原生 TS 扩展 `integrations/pi/ascend-op-rag.ts`（16 个 `ascend_*` 原生工具）+ Skill `integrations/pi/SKILL.md`
- **Codex / Claude Code**：`integrations/codex/config.toml.snippet`、`integrations/claude/mcp.json`
- **CLI 示例**：
  ```bash
  python3 src/ascend_rag/cli.py brief --operator PadV3Grad --case-name case_17 --shape 1x16x18x3840 --dtype fp16 --actual-us 65.0 --read-bytes 16777216 --write-bytes 16777216 --metrics-json '{"bank_conflict_ratio":0.35,"scalar_ratio":0.45}'
  python3 src/ascend_rag/cli.py header DataCopyExtParams
  python3 src/ascend_rag/cli.py header Intrinsic_vtranspose
  python3 src/ascend_rag/cli.py rules --bottleneck bank_conflict
  python3 src/ascend_rag/cli.py search "DataCopyPad stride gap" --soc Ascend910B4 --cann 9.2.1
  ```
