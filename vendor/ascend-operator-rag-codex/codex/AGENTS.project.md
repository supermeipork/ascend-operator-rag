# AGENTS.md — Ascend 算子工程（与 ascend-kb 知识库配套）

本工程是昇腾 Ascend C / TBE 算子包（CANNJudge / 华为 ICT 昇腾赛道，基线 910B + CANN 9.1.0）。
`ascend-kb/` 是本地知识库（语料在 `ascend-kb/corpus/`，检索工具在 `ascend-kb/tools/`）。
**改任何算子代码之前，先查知识库；提交任何版本之前，先过防负优化清单。**

## 知识库使用（强制）

检索（二选一）：
- 命令行：`python3 ascend-kb/tools/search_kb.py "<问题>"`（中英文均可，例：`"CtcLossV2 resident 上限"`、`"DataCopyPad stride 单位"`）
- 若已注册 MCP（见 ascend-kb 的 README）：用 `search_kb` 工具检索，用 `read_doc` 读整篇。

动手前必须检索的三类问题：
1. **该算子的语义与边界**：`search_kb "<算子名> 语义 边界"` — 特别注意与官方文档不一致的实测语义
   （如 MultilabelMarginLoss 的 is_target 在考题包里是计数而非 0/1 掩码）。
2. **该算子的已知瓶颈与已验证优化**：`search_kb "<算子名> 瓶颈 优化"`。
3. **负优化案例**：`search_kb "负优化 <你打算用的技术>"`（如 padding、抬上限、单核、改常量），
   并通读 `ascend-kb/corpus/D-anti-regression/regression-case-library.md` 中相关条目。
   **案例库里已证伪的做法禁止重试**（如 ConfusionTransposeD 抬 FAST UB、CtcLossV2 上限 47、PadV3Grad +32B padding）。

## 防负优化纪律（强制，来自实测教训）

1. **先定位瓶颈再动手**：说不出一句话的机理（瓶颈在哪条指令/哪段同步/哪条路径），不许改代码。
   分类顺序：启动开销 → 同步串行（Span 型）→ 搬运带宽 → 标量回退 → 门/路由未命中。
2. **可达性分析先行**：改任何门限/常量前，先在 host 侧枚举目标形状，确认有多少测试点真的会改变路径；
   可达性为 0 的改动不做（CTD 抬 UB 常量即因此证伪：12,366 个形状零迁移）。
3. **一次只改一个变量**；改完必须 A/B：同一环境 ≥20 次、取中位数、±3% 决策带，msprof 抽查；
   无测量数据不得声称有收益，模型/仿真数字不得冒充设备计时。
4. **构建按评测机的方式验**：def/infershape/tiling 会被 npu_op_code_gen 在独立目录、仅 CANN include
   路径下单独编译——本地能编过不算数，本地头文件在评测机构建里不可见（LayerNormV3 v2 因此被拒）。
5. **UT 期望先对账**：host UT 里的期望字符串可能是过期占位符（如 `"0 1 0 "`）；先核对 tiling 结构与
   期望值再跑 `build.sh -u`，不要为了让 UT 过而改代码迁就占位符。
6. **提交有代价**：提交失败会覆盖排行榜已有分数；同版本重提分数也可能变低（判题噪声）。
   提交前走完 `ascend-kb/corpus/D-anti-regression/pre-submit-checklist.md`。
7. **边界用例必查**：负步长（尤其 raw end = −(n+1) 的环绕情形）、mask 组合、空张量、
   边界尺寸（如 CtcLossV2 的 S=32/33、位移 ≥64 的未定义行为）。
8. **身份核对**：改代码前确认「排行榜截图/目标算子/手里的代码包」三者是同一个算子
   （曾发生截图是 MultilabelMarginLoss、代码是 QuantUpdateScatter 的乌龙）。

## 工作流速记

- 构建：`bash build.sh -j4`；host UT：`bash build.sh -j4 -u`；设备验证：`DEVICE_ID=0 bash build.sh -j4 -e`
- 决策流程全文：`ascend-kb/corpus/D-anti-regression/optimization-decision-flow.md`
- 每个考题算子的结构化档案：`ascend-kb/corpus/C-enhanced/01..10-*.md`（语义/结构/瓶颈/优化/坑/验证清单）
- 官方口径：`ascend-kb/corpus/B-official/`、`B2-cann/`、`D-official-ops-deep/`（引用结论时注明来源层级：
  官方 > 本项目实测 > 社区文章）
