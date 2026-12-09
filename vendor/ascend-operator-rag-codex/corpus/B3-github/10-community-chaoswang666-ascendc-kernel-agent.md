# AscendC Kernel Agent（社区：Ascend C 算子自动生成与进化优化系统）

来源 URL: https://github.com/ChaosWang666/AscendC-Kernel-Agent
抓取日期：2026-12-07
来源类型：GitHub 社区仓库（非官方）+ ChaosWang666/AscendC-Kernel-Agent

## 项目定位

Autonomous Ascend C operator generation and evolutionary optimization system for Huawei Ascend NPUs.

受 AVO (Agentic Variation Operators) 启发，该系统使用 Agent Team 迭代生成、评估和进化高性能 Ascend C 自定义算子项目——产出完整的工程制品（op_host、op_kernel、CppExtension），并与 PyTorch 框架集成。

**核心公式：** `Vary(P_t) = Agent(P_t, K, f)`

| 符号 | 含义 |
| --- | --- |
| **P_t** | Version lineage — 所有已提交的算子版本及其分数 |
| **K** | Domain knowledge base — 16 skills、88K+ source files、API docs |
| **f** | Scoring function — correctness + performance（`scoring/score.sh`） |

## 架构与进化循环

Architect Agent（主 Agent）驱动进化循环，编排 Agent Team：

1. 分析当前状态与 profiling 数据；
2. 设计优化方案（DESIGN.md + PLAN.md）；
3. 派 Developer 实现代码变更；
4. 派 Reviewer 做质量验证（7 维评分、独立验证）；
5. 派 Tester 构建、部署，并通过 PyTorch 框架测试（正确性 + 性能）；
6. 若候选通过正确性且性能提升 → commit + promote 到 `best/`；
7. 循环直至停止条件。

Supervisor Agent 仅在停滞时介入（按 AVO 论文原则，非干扰式监督）：分析进化轨迹 → 生成重定向指令。

团队分工：Developer 负责 op_host/ 与 op_kernel/ 实现；Reviewer 负责 7 维评分与独立验证；Tester 负责构建→部署→PyTorch 正确性与性能测试。

## 项目结构

```text
├── agents/                            # Agent Team definitions
│   ├── AGENTS.md                      # Team orchestration entry point
│   ├── architect/                     # Main Agent: design + dispatch
│   ├── developer/                     # Code implementation
│   ├── reviewer/                      # Code review (7-dimension scoring)
│   ├── tester/                        # Build → Deploy → PyTorch testing
│   └── supervisor/                    # Non-interfering evolution oversight
├── scoring/                           # Scoring pipeline
│   ├── score.sh                       # 9-step orchestrator
│   ├── compile.sh                     # Custom operator project build
│   ├── deploy.sh                      # .run package deployment
│   ├── build_pybind.sh                # CppExtension Python binding
│   ├── test_correctness.py            # PyTorch framework correctness
│   ├── test_performance.py            # NPU Event-based timing
│   ├── compute_score.py               # Score aggregation
│   └── configs/                       # Per-operator scoring configs
├── evolution/
│   ├── config.yaml                    # Evolution parameters
│   ├── state.json                     # Persistent state (runtime)
│   ├── scores/                        # Per-version score JSONs
│   └── redirects/                     # Supervisor redirect directives
├── workspace/
│   ├── specs/                         # Operator specifications
│   ├── templates/                     # CppExtension + reference templates
│   ├── runs/{op_name}/
│   │   ├── best/                      # Current best (read-only baseline)
│   │   │   └── {OpName}Custom/        # Custom operator project
│   │   ├── attempts/step_{N}/         # Candidate workspaces
│   │   └── test/                      # PyTorch test infrastructure
│   └── deploy/opp/                    # Operator deployment directory
├── Knowledge-base/
│   └── coding-sources/                # 88K+ reference implementations & API docs
├── .claude/skills/                    # 16 structured domain skills
├── AVO-paper/                         # Reference paper
├── spec.md                            # Full technical specification
└── CLAUDE.md                          # Agent knowledge index
```

## Custom Operator Projects

系统生成的是**完整的自定义算子工程项目**（不是简单的 kernel 直调）：

```text
{OpName}Custom/
├── {op_name}_custom.json      — Operator definition (inputs/outputs/types)
├── build.sh                   — Build orchestrator
├── op_host/                   — Host side (OpDef + TilingFunc + InferShape)
├── op_kernel/                 — Device side (AscendC Kernel)
└── build_out/
    └── custom_opp_*.run       — Self-extracting deployment package
```

测试通过 PyTorch 框架完成：

1. 构建算子项目 → 部署 → 构建 CppExtension Python 绑定；
2. 用 `torch.allclose` 对比 `Model`（PyTorch 原生）与 `ModelNew`（自定义算子）；
3. 用 NPU Event 计时测性能。

## Scoring Pipeline

评分系统（`scoring/score.sh`）采用**分层早退（tiered early-exit）**策略：

```text
Build → Deploy → Python Bind → Smoke Correctness → Representative Correctness
    → Representative Performance → [Stress Correctness + Performance]
```

- Build/Deploy/Bind 失败 → score 0，早退；
- Smoke correctness 失败 → 早退；
- Performance 与当前 best 比较，必须超过 `min_improvement_ratio`（默认 2%）才触发 stress tests；
- Stress tests 只在候选有希望时运行。

### 正确性阈值（Correctness Thresholds）

| dtype | rtol | atol |
| --- | --- | --- |
| FP32 | 1e-5 | 1e-5 |
| FP16 | 1e-3 | 1e-3 |
| BF16 | 1e-2 | 1e-2 |

## Knowledge Base（三层检索架构）

| Layer | Content | Access |
| --- | --- | --- |
| **L1** | `CLAUDE.md` — global index (<4K tokens) | Auto-loaded every session |
| **L2** | 16 Skills — structured domain knowledge | On-demand file read |
| **L3** | 88K+ source files — reference implementations, API docs | Grep/Glob search |

## Supported Hardware

| Codename | Chip | Architecture | Key Features |
| --- | --- | --- | --- |
| A2 | Ascend 910 | arch32 (DAV_1001) | — |
| A3 | Ascend 910B / 310P | arch32 (DAV_2201/3002) | Production target |
| A5 | Ascend 950 | arch35 (DAV_3510) | Regbase, SIMT, FP8 |

## Quick Start

### Prerequisites

- Huawei CANN toolkit installed（`/usr/local/Ascend/ascend-toolkit/`）
- Ascend NPU device available
- Python 3.8+ with PyTorch and torch_npu
- CMake

### Run the evolution loop

```bash
# Configure your operator in evolution/config.yaml, then:
claude --print -p "读取 agents/AGENTS.md 和 evolution/config.yaml，开始执行进化循环"
```

### Score a single candidate

```bash
bash scoring/score.sh workspace/runs/{op_name}/attempts/step_0 scoring/configs/default.json
```

### Build and test an operator manually

```bash
# Build custom operator project
cd workspace/runs/{op_name}/attempts/step_0/{OpName}Custom
./build.sh

# Deploy
cd build_out && ./custom_opp_*.run

# Build Python binding
cd workspace/runs/{op_name}/test/CppExtension
bash build_and_run.sh

# Test correctness
python3 scoring/test_correctness.py \
    --reference workspace/runs/{op_name}/test/reference.py \
    --config scoring/configs/default.json \
    --output result.json
```

## Configuration（evolution/config.yaml 关键参数）

| Parameter | Default | Description |
| --- | --- | --- |
| `project_mode` | custom_operator | Project type (custom_operator / direct_invoke) |
| `max_wall_time` | 168h (7 days) | Maximum evolution runtime |
| `max_versions` | 100 | Maximum committed versions |
| `max_session_duration` | 15m | Per-session agent time limit |
| `stall_threshold` | 5 | Consecutive no-improvement rounds before redirect |
| `min_improvement_ratio` | 0.02 | Minimum 2% performance gain to commit |
| `warmup_rounds` | 10 | Performance test warmup rounds |
| `repeat_rounds` | 100 | Performance test measurement rounds |

## References

- AVO paper：`./AVO-paper/`
- Technical specification：`./spec.md`
- Agent knowledge index：`./CLAUDE.md`
- Agent Team definition：`./agents/AGENTS.md`
