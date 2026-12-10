# Ascend Operator Intelligence RAG v3.1 (`ascend-operator-rag`)

基于**第一性原理**、并在真实 **Ascend 910B4 + CANN 9.2.1** 硅片上完成 BiSheng AscendC 裸内核微基准与 `msprof op` 8-CSV 实测标定的极限算子优化 RAG 系统（**Tree-sitter C++ AST + BGE Neural Embedding & Cross-Encoder Reranker + Tier-5 真实 CANN 头文件真值 + 实机 910B4 硅片实证表 + 华为官方算子源码仓 + ZMD 30+ 知识库联邦 + 静态微架构审计 + 50 点强制闭环 Harness + Antigravity/Gemini 原生插件**）。

---

## 核心技术架构（全部 6 大硬伤逐一闭环）

1. **真实 Neural Embedding + Cross-Encoder Reranker（CPU ONNX 零 GPU 依赖）**
   - `BAAI/bge-small-zh-v1.5`（512 维中英双语稠密向量）+ `Xenova/ms-marco-MiniLM-L-6-v2` Cross-Encoder 重排序（也支持 `config.yaml` 外接 OpenAI 兼容 Embedding/Rerank API；无 `fastembed` 环境自动平滑降级）。
2. **Tree-sitter C++ AST 代码图谱 + 华为官方真实算子源码大仓**
   - 集成 **2,231 个真实 AscendC `.cpp/.h/.hpp` 源码文件 + 160 篇优化案例**（Huawei `ops-nn`、`catlass`、`HyosungSink/CANN-AscendC-optimization-Cases` 67 案例）。
   - 用真实 `tree-sitter-cpp` 解析 Host Tiling ↔ `TilingData` ↔ Kernel ↔ API 依赖图。
3. **预编译静态微架构审计器（`audit_ascendc_kernel`）**
   - 编译前毫秒级静态检查：**192 KB UB 静态预算溢出**、32B 对齐、910B4 **512B Bank-Group 冲突**、循环内 `PipeBarrier<PIPE_ALL>()`、热循环标量除/模、`SetFlag/WaitFlag` 失衡、`DataCopyPad` stride gap 陷阱、`Ascend910B4.ini` 原生不支持 BF16 Vector / FP32 Transpose、`SetAtomicAdd` 未配 `SetAtomicNone`。
4. **Tier-5 实机硅片真值层（采自真实 Ascend 910B4 + CANN 9.2.1）**
   - **2,188 个 CANN 9.2.1 官方 AscendC 头文件**解析出的 **11,310 条真值声明**（8,703 `__aicore__` API + 2,166 Struct + 263 Enum + `Ascend910B4.ini` 全量 `Intrinsic_*` dtype 表）。
   - **实机 `msprof op` + BiSheng AscendC 微基准标定真值**：
     - 40 AIV / 20 AIC / 实测额定频率 **`1650 MHz`** / 96 MiB L2 / `msprof op` 冷 L2 48MB `Add` 实测整卡 HBM 有效带宽 **`1,088 GB/s`** / Cube FP16 **`235.08 TFLOPS`**；
     - **UB Bank-Conflict 实证**：512B 周期下 `+0/+32/+64/+128/+512/+1024B` 满冲突（344 us），**`+256B` / `+768B` 稳定提速 `1.82×`（189.7 us）**；
     - **同步原语实证**：热循环下 `TQue EnQue/DeQue`（261 us）比 `SetFlag/WaitFlag`（103.2 us）慢 **`2.53×`**，`PipeBarrier<PIPE_ALL>()` 额外拖慢 **`+35.3%`**；
     - **DMA 粒度实证**：40-AIV `DataCopy 16KB`（`643.4 GB/s`）比 `256B`（`157.6 GB/s`）快 **`4.1×`**；对齐 `DataCopyPad >= 16KB` 零损耗（`643.5 GB/s`），2B 非对齐仅损 4%，但 `256B` 非对齐骤降至 `131.9 GB/s`。
5. **官方 `msprof op` 全 8-CSV 目录解析器 + 硬件状态向量零噪简报（`build_optimization_brief`）**
   - 原生解析 `OpBasicInfo.csv` / `PipeUtilization.csv` / `ArithmeticUtilization.csv` / `Memory.csv` / `MemoryL0.csv` / `MemoryUB.csv` / `L2Cache.csv` / `ResourceConflictRatio.csv`，精准识别 DVFS 降频、ICache 缺失、L2 命中率低、`bankgroup_cflt` vs `bank_cflt`、FixPipe 未对齐。
   - `build_optimization_brief` 将物理 Roofline 锚点 + 历史失败禁忌表 + 跨算子 Motif 因果规则 + Tier-5 头文件护栏压缩为 ~2k token 零噪作战简报。
6. **50 测评点强制闭环 Harness & 裸原语标定脚本**
   - [tools/closed_loop_harness.py](tools/closed_loop_harness.py)：`init-cases` 生成 50 点实测 Roofline 优先级榜单；`run-round` 强制串联 `静态审计 → 抓 git diff → 跑评测与 msprof → 自动写回实验库（失败自动标 failed/rolled_back）→ 自动吐下一轮 Brief`。
   - [tools/calibrate_ascendc_910b4.py](tools/calibrate_ascendc_910b4.py)：支持任意昇腾机一键重标定及导出 AscendC UB Bank Conflict 裸内核微基准模板。

---

## 快速开始

```bash
git clone https://github.com/supermeipork/ascend-operator-rag.git
cd ascend-operator-rag

# 推荐完整安装（含 Tree-sitter C++ AST + BGE Neural Embedding & Cross-Encoder Reranker）
python3 -m venv .venv && source .venv/bin/activate
pip install numpy requests PyYAML tree-sitter tree-sitter-cpp fastembed

# 1. 构建完整索引（本地语料 + 官方 ops-nn/catlass/67案例 + 50张ZMD离线核心卡 + Tier-5 11.3k头文件 + BGE 神经向量 + 因果规则）
python3 src/ascend_rag/cli.py ingest --rebuild

# 2. 验证 10 项端到端测试 + 70 题硬核 RAG 量化评测（含隐式语义 + 静态内核审计）
python3 tests/test_rag_eval.py
python3 tests/eval_rag_metrics.py
```

## Agent 调用接口（全部位于 `integrations/`，按需自行接入）

- **Antigravity (AGY) & Gemini 原生接入**：见 [integrations/antigravity/README.md](integrations/antigravity/README.md)
  - 官方 Antigravity 插件包：`integrations/antigravity/plugin/`（`plugin.json` + `mcp_config.json` + `hooks.json` [SessionStart 硅片锚点 + PreToolUse 预编译 UB/Bank 审计闸门] + `rules/AGENTS.md` + `skills/ascend-extreme-opt/SKILL.md`）
  - 极简第一性原理 MCP Profile：`--profile extreme`（7 个核心工具，降低模型工具选择熵）或 `--profile full`（全部 19 工具）
  - Gemini Python SDK (`google-genai`) 原生 Function Calling 适配器：`integrations/antigravity/gemini_tools.py`
- **MCP Server（19 工具 / 7 工具 extreme 模式）**：stdio (`python3 src/ascend_rag/mcp_server.py [--profile extreme]`) / Streamable HTTP (`POST http://127.0.0.1:8765/mcp[?profile=extreme]`)
- **HTTP REST + OpenAPI 3.1**：`python3 src/ascend_rag/cli.py serve --host 127.0.0.1 --port 8765`
- **DSH / Pi / Codex / Claude**：见 `integrations/dsh/`、`integrations/pi/`、`integrations/codex/`、`integrations/claude/`
- **50 点闭环 Harness**：
  ```bash
  python3 tools/closed_loop_harness.py init-cases cases50.json --operator PadV3Grad
  python3 tools/closed_loop_harness.py run-round --operator PadV3Grad --repo-dir /path/to/op --kernel-file op_kernel/pad.cpp --hypothesis "..." --modification "..." --msprof-path ./msprof_out
  ```
