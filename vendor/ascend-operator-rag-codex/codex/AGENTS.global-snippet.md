# 追加到 ~/.codex/AGENTS.md 的片段（全局生效）
# 把 KB 路径改成你放置 ascend-operator-rag-codex 的实际绝对路径。

## Ascend 算子知识库（本地 RAG）

处理任何昇腾 Ascend C / TBE 算子代码（op_host、op_kernel、tiling、UT）时：
1. 先检索本地知识库再动手：
   `python3 /ABSOLUTE/PATH/ascend-operator-rag-codex/tools/search_kb.py "<问题>"`
   （或用已注册的 MCP 工具 `search_kb` / `read_doc`，注册方法见该目录 README。）
2. 优化类改动必须先查防负优化案例库：
   `/ABSOLUTE/PATH/ascend-operator-rag-codex/corpus/D-anti-regression/regression-case-library.md`
   案例库中已证伪的做法禁止重试；没有可达性分析不许改门限/常量；没有 A/B 测量（≥20 次中位数、±3% 带）
   不得声称优化有效；模型/仿真数字不得冒充设备计时。
3. 提交评测前走完同目录的 `pre-submit-checklist.md`（提交失败会覆盖排行榜分数）。
4. 回答中引用结论时注明来源层级：官方文档 > 本项目实测 > 社区文章。
