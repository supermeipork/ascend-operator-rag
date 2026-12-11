---
name: ascend-extreme-opt
description: >-
  Use whenever optimizing, writing, debugging, profiling, or auditing Huawei Ascend 910B4 (CANN 9.2.1)
  AscendC or Triton-Ascend operators. Triggers on requests mentioning Ascend, 910B4, CANN, AscendC,
  msprof, UB bank conflict, DataCopyPad, SetFlag/WaitFlag, TilingData, or 50-case operator optimization.
---

# Ascend 910B4 Extreme Operator Optimization Runbook

Follow this exact 6-step closed loop using the `ascend-rag` MCP server tools (`build_optimization_brief`, `lookup_cann_header`, `audit_ascendc_kernel`, `search_cann_docs`, `read_document`, `record_experiment`, `compare_experiments`):

## Step 1: Anchor Physical Reality (Roofline Hit-List)
- Import all evaluation shapes via `/home/jack/ascend-operator-rag/tools/closed_loop_harness.py init-cases <cases50.json> --operator <Op>` or call `build_optimization_brief` per bottleneck case.
- Prioritize by **`(actual_us - roofline_min_us) × score_weight`**. Never waste iterations on cases already >88% of calibrated 910B4 bandwidth/compute ceiling.

## Step 2: Pull a Zero-Noise Decision Brief (Hardware State Vector)
Call `build_optimization_brief` with `operator`, `case_name`, `shape`, `dtype`, `actual_us`, `read_bytes`, `write_bytes`, `flops`, and `msprof_path` (8-CSV `msprof op` directory) or `msprof_metrics`:
- Read **Section 2 (Tabu List)** first so you NEVER repeat a failed or rolled-back modification.
- Use **Section 3 (Cross-Operator Motif Transfer)** to borrow proven schedules from official `ops-nn` / `catlass` / 67-case implementations.

## Step 3: Verify Tier-5 Ground Truth & Reference Kernels
- Call `lookup_cann_header` for every AscendC API/struct you touch (11,310 real CANN 9.2.1 headers + `Ascend910B4.ini` intrinsic dtype maps).
- Call `search_cann_docs` + `read_document` to inspect full Huawei `ops-nn` / `catlass` / ZMD Wiki implementations.

## Step 4: Apply Verified 910B4 Silicon Laws
- **UB Bank-Group (512B cycle)**: dual-source Vector loops collide at `+0/+32/+64/+128/+512/+1024B`; offset by **`+256B` or `+768B`** (`1.82×` live-verified speedup).
- **Sync Overhead**: `TQue EnQue/DeQue` is **`2.53×` slower** than paired `SetFlag/WaitFlag` in hot small-tile loops; `PipeBarrier<PIPE_ALL>()` adds **`+35.3%`** penalty.
- **DMA Granularity**: merge GM↔UB transfers to `>= 4KB–16KB` (`16KB=643 GB/s` vs `256B=158 GB/s`); aligned `DataCopyPad >= 16KB` has 0% penalty, misaligned 256B drops to `132 GB/s`.
- **Silicon Dtype Limits**: BF16 has NO native Vector math on 910B4 (`Cast` → FP32 → compute → `Cast`); `vtranspose` is 16-bit only.
- **Specialization**: cluster shapes into $O(1)$ dispatch buckets, hoist shape/tile/stride into `constexpr` templates, and sweep schedules systematically without overfitting input values.

## Step 5: Pre-Compile Static Audit
- Always call `audit_ascendc_kernel(code_or_path, dtype=...)` BEFORE compiling to catch UB > 192KB overflow, 32B misalignment, 512B bank collisions, `PipeBarrier<PIPE_ALL>()` in loops, unbalanced `SetFlag/WaitFlag`, or BF16/Transpose hardware violations.

## Step 6: Execute, Profile (`msprof op`), and Mandatory Write-Back
- Compile, verify correctness (zeros, extremes, boundaries, multi-seed), benchmark, and profile with `msprof op`.
- **Mandatory**: call `record_experiment` with `git_commit`, `parent_commit`, `hypothesis`, `per_shape_results`, `status` (`success` / `failed` / `rolled_back`), and `failure_reason`.
- Call `compare_experiments(exp_a, exp_b)` to verify zero regressions across all shapes.
