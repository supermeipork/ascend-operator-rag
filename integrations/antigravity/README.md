# Antigravity (AGY) & Gemini 原生接入指南

提供三种完全符合第一性原理的官方接入方式（均不自动修改你的 `~/.gemini/` 配置，按需复制启用）：

---

## 方式一：Antigravity 原生插件（最推荐 — 一步挂载 MCP + Hooks + Rules + Skill）

将整个 [plugin/](plugin/) 目录复制到：
- **项目级**（仅当前算子工程生效）：`<你的算子仓库>/.agents/plugins/ascend-operator-rag/`
- **全局级**（所有会话生效）：`~/.gemini/config/plugins/ascend-operator-rag/`

然后把 `mcp_config.json` 中的 `/ABS/PATH/TO/ascend-operator-rag` 替换为你的实际路径（并在 `env` 中设置 `ASCEND_RAG_ROOT`，让 Hooks 也能定位到 RAG 目录）。

插件自动激活四大第一性原理机制：
1. **7 工具极简低噪 MCP Profile（`--profile extreme`）**：
   - `build_optimization_brief`（硬件状态向量 → 实测 Roofline + 历史失败禁忌表 + 跨算子 Motif 因果规则 + Tier-5 CANN 9.2.1 头文件护栏）
   - `audit_ascendc_kernel`（Tree-sitter C++ AST 预编译静态微架构审计）
   - `lookup_cann_header`（11,310 条真实 CANN 9.2.1 头文件与 `Ascend910B4.ini` 指令表）
   - `search_cann_docs`（BGE 神经向量 + FTS5 + Cross-Encoder + ZMD 35,156 卡 + 华为 `ops-nn`/`catlass`/67 案例）
   - `read_document`（统一全文读取）
   - `record_experiment`（强制实验记忆写回）
   - `compare_experiments`（逐 Shape 加速与回归对比）
   > 如需全部 19 个工具，将 `--profile extreme` 改为 `--profile full`（或去掉该参数）。
2. **`SessionStart` 硅片物理锚点 Hook**（[hooks/session_start_silicon.py](plugin/hooks/session_start_silicon.py)）：会话启动自动注入实机 910B4 + CANN 9.2.1 物理真值（1,088 GB/s、+256B 1.82×、TQue 2.53×、DataCopy 16KB）。
3. **`PreToolUse` 预编译静态安全闸门 Hook**（[hooks/pre_compile_audit.py](plugin/hooks/pre_compile_audit.py)）：拦截 `bisheng`/`ccec`/`cmake`/`build.sh` 编译命令，自动对工作区修改过的 AscendC `.cpp/.h` 执行 Tree-sitter AST + 192KB UB/对齐/BF16 静态审计，发现 `CRITICAL`/`ERROR` 缺陷立即阻断提示，避免白等 30 秒编译报错。
4. **工程规范 Rule + 50 点极限调优 Skill**：[rules/AGENTS.md](plugin/rules/AGENTS.md) 与 [skills/ascend-extreme-opt/SKILL.md](plugin/skills/ascend-extreme-opt/SKILL.md)。

---

## 方式二：仅接 Antigravity 全局 MCP (`~/.gemini/config/mcp_config.json`)

- **Stdio 模式**（本地零常驻进程）：复制 [mcp_config.stdio.json](mcp_config.stdio.json)
- **Streamable HTTP 模式**（多 Agent / 多 Subagent / Swarm 共享热缓存 BGE 模型）：
  先启动 `python3 src/ascend_rag/cli.py serve --host 127.0.0.1 --port 8765`，再复制 [mcp_config.http.json](mcp_config.http.json)（端点 `http://127.0.0.1:8765/mcp?profile=extreme`）。

---

## 方式三：Gemini Python SDK (`google-genai`) 原生 Function Calling

如果用 Python 驱动 Gemini 跑高并发 Best-of-N / 进化搜索，直接导入 [gemini_tools.py](gemini_tools.py)：

```python
from integrations.antigravity.gemini_tools import GeminiRAGToolbox

toolbox = GeminiRAGToolbox(profile="extreme")  # 7 个第一性原理核心工具（或 "full" 19 工具）
# toolbox.declarations -> 直接传入 google.genai types.GenerateContentConfig(tools=[{"function_declarations": toolbox.declarations}])
# toolbox.execute(name, args) -> 直接执行并返回低 token Markdown/JSON
```
