---
name: ascend-extreme-opt
description: >-
  General first-principles closed-loop workflow for pushing any Huawei Ascend 910B4 (CANN 9.2.1)
  AscendC or Triton-Ascend operator to physical Roofline limits using the 10-tool ascend-rag MCP.
---

# Ascend 910B4 Extreme Operator Optimization Runbook

1. Anchor Roofline via `build_optimization_brief` (check Tabu List first!) or `rank_compass_headroom`.
2. Verify all CANN 9.2.1 API signatures/structs via `lookup_cann_header`; inspect official `ops-nn`/`catlass` via `search_cann_docs` + `read_document`.
3. Solve UB/512B-bank offsets via `solve_ub_schedule`; audit modified kernels via `audit_ascendc_kernel`.
4. Inspect compiled `.o` disassembly via `inspect_kernel_isa` (`msobjdump` on `nb`) to eliminate hidden stack frames, spills, `SET_VECTOR_MASK` churn, and ICache bloat.
5. Verify correctness (zeros, extremes, boundaries, multi-seed), benchmark under aligned L2/DVFS conditions, and record EVERY round via `record_experiment` + `compare_experiments`.
