---
name: ascend-extreme-opt
description: >-
  First-principles closed-loop workflow for pushing Ascend 910B4 (CANN 9.2.1) AscendC/Triton
  operators to physical Roofline limits across known evaluation shapes using the Ascend Operator Intelligence RAG.
---

# Ascend 910B4 Extreme Operator Optimization Runbook

Follow this exact 6-step loop to push an operator (especially a 50-case benchmark suite) to 90%+ of physical silicon limits on `Ascend910B4` (`CANN 9.2.1`):

## Step 1: Anchor Physical Reality (Roofline Hit-List)
- Import all 50 evaluation cases via `tools/closed_loop_harness.py init-cases <cases50.json> --operator <Op>` (or call `build_optimization_brief` per bottleneck case).
- Sort cases by **`(actual_us - roofline_min_us) × score_weight`**. Never waste iterations on cases already >88% of calibrated 910B4 bandwidth/compute ceiling.

## Step 2: Pull a Zero-Noise Decision Brief (Hardware State Vector)
Call `build_optimization_brief` with:
- `operator`, `case_name`, `shape`, `dtype`, `actual_us`, `read_bytes`, `write_bytes`, `flops`, and `msprof_path` (the full 8-CSV `msprof op` directory) or `msprof_metrics`.
- Read **Section 2 (Tabu List)** first so you NEVER repeat a failed or rolled-back modification.
- Use **Section 3 (Cross-Operator Motif Transfer)** to borrow proven schedules from official `ops-nn` / `catlass` / 67-case implementations.

## Step 3: Verify Tier-5 Ground Truth & Reference Kernels
- Call `lookup_cann_header` for every AscendC API/struct you plan to touch (e.g. `DataCopyExtParams`, `DataCopyPad`, `SetFlag`, `WholeReduceSum`, `Intrinsic_vtranspose`).
- Call `search_cann_docs` + `read_document` to inspect real Huawei `ops-nn` / `catlass` / ZMD Wiki implementations (read full source before copying patterns).

## Step 4: Architectural Specialization (50-Case Limit Strategy)
- **Cluster shapes into $O(1)$ dispatch buckets** (or 1v1 templates for top-weight cases) rather than forcing one generic kernel.
- **Promote shape/stride/tile/loop counts to `constexpr` template parameters** to eliminate integer `/` `%` and crush `scalar_ratio`.
- **Decouple structure from hyper-parameters**: write parameterized kernel templates, let a local grid/Bayesian autotuner sweep `(blockDim, tileSize, BUFFER_NUM, unroll)` on 910B4, and bake optimal configs into static host tiling lookup tables.
- **Apply verified 910B4 silicon laws**:
  - Dual-source UB Bank Conflict → `+256B` or `+768B` offset (1.82× verified speedup);
  - High-frequency small-tile loop → manual `SetFlag/WaitFlag` instead of `TQue` (2.53× less sync overhead);
  - Small shapes → eliminate dynamic Host Tiling & redundant `InitOutput` on full-overwrite branches;
  - GM↔UB transfers → coalesce to `>= 4KB–16KB`.

## Step 5: Pre-Compile Static Audit
- Always call `audit_ascendc_kernel(code_or_path, dtype=...)` BEFORE compiling to catch UB > 192KB overflow, 32B misalignment, 512B bank collisions, `PipeBarrier<PIPE_ALL>()` inside loops, unbalanced `SetFlag/WaitFlag`, or BF16/FP32 unsupported intrinsics in milliseconds.

## Step 6: Execute, Profile (`msprof op`), and Mandatory Write-Back
- Compile, run full correctness (zeros, extremes, boundaries, multi-seed), run L2-state-aligned 50-case benchmark, and collect `msprof op` 8-CSV metrics (`PipeUtilization`, `Memory`, `L2Cache`, `ResourceConflictRatio`).
- **Mandatory**: call `record_experiment` (or run `tools/closed_loop_harness.py run-round`) recording `git_commit`, `parent_commit`, `git_diff`, `hypothesis`, `per_shape_results`, `status` (`success` / `failed` / `rolled_back`), and `failure_reason`.
- Call `compare_experiments(exp_a, exp_b)` to guarantee zero regressions on other cases before advancing.
