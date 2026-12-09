# Ascend Operator Intelligence RAG (`ascend-operator-rag`)

面向昇腾 910B4 / 910B3 / 910C 极限算子优化的统一工程 RAG 系统，整合：

1. **本地精选语料与实证库**（内置于 `vendor/ascend-operator-rag-codex/`）：1,073 篇 Markdown 文档（`A-local` ~ `G-case-library`）、19 张精编案例卡片、166 条错误签名、1,780 条历史 benchmark 实测记录、910B4 硬件 Roofline 基线；
2. **ZMD Wiki 30+ 知识库实时联邦**（`https://wiki.zhongmengdong.tech/`）：35,156+ 知识卡（`cannbot`, `cann-docs`, `asc-stl`, `cannbot-skills`, `recipes`, `cann-bench`, `npu-simulator`, `pypto-gym`, `cannbot-dsl` 等），支持并发联邦检索与 SQLite Read-Through 本地持久化缓存（读卡后自动进入本地 FTS5 索引，支持离线复用）。

## 核心架构（六大知识层 + 五路混合检索）

| 模块 | 实现 |
|---|---|
| 硬件与版本基线 | 内置 `Ascend910B4` / `910B3` / `910B2` / `910C` Roofline 参数与硬件/CANN 版本标签抽取 |
| 五路混合检索 | ① SQLite FTS5/BM25（支持驼峰/下划线/中文 bigram） ② 384 维 Numpy 向量检索（可选外接 OpenAI 兼容 Embedding API） ③ 结构化 SQL 过滤（SoC/CANN/算子/瓶颈/证据等级） ④ Code Graph（Host Tiling ↔ TilingData ↔ Kernel ↔ API） ⑤ 硬件+CANN 兼容性感知与证据质量分级重排 |
| 实验记忆库 | SQLite `experiments` + `experiment_shapes` 表，完整保存 `git_commit`、`git_diff`、假设、修改、正确性、逐 Shape 耗时、失败/回滚原因，自动同步至混合检索，提供逐点冠军榜 (`leaderboard`) 与跨版本逐 Shape 对比 (`exp-compare`) |
| 性能剖析与 Roofline | `analyze_msprof` 解析 `msprof` CSV/JSON 或流水占比，计算 910B4 理论下界 $T_{\min}$、达成率与带宽利用率，自动识别瓶颈并联动检索对应优化方案 |

## 快速开始（任意 Linux / 910B4 机器）

```bash
git clone https://github.com/supermeipork/ascend-operator-rag.git
cd ascend-operator-rag
pip install numpy requests PyYAML   # 仅需这 3 个轻量依赖（也可直接用系统自带）

# 构建本地统一 SQLite 索引（FTS5 + 向量 + Code Graph + 历史实验库）
python3 src/ascend_rag/cli.py ingest --rebuild

# 验证端到端 10 项评测
python3 tests/test_rag_eval.py
```

## Agent 调用接口（全部位于 `integrations/`，按需手动接入）

1. **DSH (`dsh`)**
   - MCP (stdio)：参考 `integrations/dsh/cordis.patch.stdio.yml`
   - MCP (Streamable HTTP)：先跑 `python3 src/ascend_rag/cli.py serve --port 8765`，再参考 `integrations/dsh/cordis.patch.http.yml`
   - DSH Skill 模板：`integrations/dsh/ascend-op-rag.md`
2. **Pi (`pi` / `@mariozechner/pi-coding-agent`)**
   - 原生 TypeScript Extension：`integrations/pi/ascend-op-rag.ts`（注册 13 个 `ascend_*` 工具，支持 `ASCEND_RAG_URL` / `ASCEND_RAG_ROOT`）
   - Pi Skill：`integrations/pi/SKILL.md`
3. **Codex / Claude Code / 通用 MCP**
   - `integrations/codex/config.toml.snippet`、`integrations/claude/mcp.json`
4. **REST HTTP API + OpenAPI 3.1 + Streamable HTTP MCP (`/mcp`)**
   ```bash
   python3 src/ascend_rag/cli.py serve --host 127.0.0.1 --port 8765
   # GET  http://127.0.0.1:8765/llms.txt
   # GET  http://127.0.0.1:8765/openapi.json
   # GET  http://127.0.0.1:8765/api/search?q=DataCopyPad&format=md
   # POST http://127.0.0.1:8765/mcp
   ```
5. **CLI**
   ```bash
   python3 src/ascend_rag/cli.py discover --format json
   python3 src/ascend_rag/cli.py search "PadV3Grad bank conflict 32B" --soc Ascend910B4 --cann 9.1.0
   python3 src/ascend_rag/cli.py api DataCopyPad --soc Ascend910B4
   python3 src/ascend_rag/cli.py code "TilingData" --operator PadV3Grad
   python3 src/ascend_rag/cli.py msprof --operator PadV3Grad --case-name case_17 --actual-us 42.3 --read-bytes 16777216 --write-bytes 16777216 --metrics-json '{"mte2_ratio":0.72,"vec_ratio":0.25,"scalar_ratio":0.45}'
   python3 src/ascend_rag/cli.py index-repo /path/to/operator-repo --operator PadV3Grad
   python3 src/ascend_rag/cli.py sync-zmd --domain ops --technology ascendc --limit 50
   ```
