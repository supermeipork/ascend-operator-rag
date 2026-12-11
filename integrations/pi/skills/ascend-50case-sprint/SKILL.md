---
name: ascend-50case-sprint
description: >-
  Push a 50-case Huawei Ascend 910B4 (CANN 9.2.1) operator (e.g. ConfusionTransposeD #2323) to its
  true physical silicon limit using Pi v5.0: Phase 0.5 Floor-Peeling (`ascend_floor_peel`), Root-Cause
  Clustered Batch Harvest (`ascend_nb_eval`, `ascend_nb_sweep`, `ascend_git_verdict`), live 8-CSV
  `ascend_nb_msprof`, Dual-Model Parallel MAP-Elites (`ascend_parallel_evolve`), and 10 direct ascend-rag MCP tools.
---

# Ascend 910B4 50-Case Extreme Sprint Playbook (Pi v5.0 Floor-Peeling & Cluster-Harvest Machine)

Full 50-case shape/dtype/perm/tolerance geometry metadata lives in `references/cases50.md` (strictly geometry/tiling metadata — NEVER overfit input values!).

## Physical Anatomy of the 50 Cases (ConfusionTransposeD #2323)
- **Live CANN 9.2.1 Empty-Kernel Floor (`T_empty`)**: `0.987–1.010 µs` = `0.526 µs` STARS + `0.461 µs` BiSheng ABI (`1,936 B` constant `X29/X30` frame + `DCCI`).
  - With `plat_offset = +2.58 µs`, cases already at `0.99–1.14 µs` (e.g. `42, 46, 10, 13, 14, 40, 47, 2, 3, 4, 12, 35, 22, 45`) have **0–150 ns** of real excess left. Do NOT waste single-case rounds on them unless Phase 0.5 `ascend_floor_peel` finds a global launch lever!
- **Cluster 1 — `cluster_multicore_backfire` (`blk = 2..8` on `2–64 KB` tensors, ~6 cases = `+3.4 pts`)**:
  - `c30 (64KB, blk=8)`, `c20 (blk=3)`, `c18 (blk=4)`, `c29 (64KB, blk=8)`, `c16 (blk=2)`, `c26 (blk=4)`.
  - **Root Cause**: Multi-core STARS fanout adds `+0.4–0.6 µs`.
  - **Attack**: Collapse to `blk = 1` single-core vectorized UB path (or sweep `blk = 1 vs 2` via `ascend_nb_sweep`) in ONE batch round!
- **Cluster 2 — `cluster_scalar_micro_excess` (`blk = 1` with `raw_us >= T_empty + 0.25 µs`, ~20 cases = `+6.3 pts`)**:
  - Top targets: `c49, c41, c0, c15, c11, c19, c43, c38, c28, c17, c6, c36, c21, c1...`
  - **Root Cause**: Scalar UB element loops (`msprof scalar_ratio = 47%–73%`), dead trailing `MTE3_MTE2` sync, and unaligned `DataCopyPad` loops.
  - **Attack**: Batch-vectorize `4–6` cases per round using `VNCHWCONV` (16×16 1-insn transpose), `Gather` (uint32 byte-offset table in UB), `GatherMask`, or aligned 32B `DataCopy` block-stride + remove trailing `MTE3_MTE2` sync!
- **Cluster 3 — `cluster_hbm_large` & Bloated `schMode_4` (`c31/c32/c33`, 2–4 MiB = `+1.5 pts`)**:
  - `c31 (4 MiB fp32)`, `c32 (2 MiB fp16)`, `c33 (2 MiB int8)`.
  - **Root Cause**: `schMode_4` is `13.2 KiB` (`81%` 16K ICache) with `944 B` user stack & `743` register spills; `c32` has suboptimal tile/40-AIV utilization; `c33` byte transpose needs zero-spill `VNCHWCONV` + `+256B mod 512` UB bank layout.

## Pi v5.0 Closed-Loop Execution Protocol
1. **Phase 0 (Baseline + `llvm-objdump -d` ISA X-Ray)**:
   - Run `ascend_nb_eval(mode="compass")` → `ascend_git_verdict(action="promote", niche="baseline", ...)`.
   - Run `inspect_kernel_isa(target_path="nb:~/fiftyevaluation/code/build/op_kernel/ascendc_kernels/binary/ascend910b")` (real `elf64-hiipu` disassembly).
2. **Phase 0.5 (MANDATORY Silicon Floor-Peeling)**:
   - If `common_mode_floor_detected == true`, immediately run **`ascend_floor_peel()`** (or `/sprint-peel`) BEFORE any single-case optimization!
   - If `global_lever_found == true` (e.g. `NO_KERNEL_TASK_TYPE` or `notail_sync` saves `>= 0.05 µs`), apply that global lever across all micro kernels on Round 1!
3. **Phase 1 (Clustered Batch Harvest)**:
   - Read `cluster_action_plan[0]` from `ascend_nb_eval` / `.opt_sprint_state.json`.
   - Call `build_optimization_brief` (Tabu List!) + `lookup_cann_header` + (if UB layout) `solve_ub_schedule`.
   - Apply ONE clean structural batch optimization targeting `3–6` cases in that cluster (harvesting `+0.8 ~ +3.5 pts` per round, dwarfing `±0.05` jitter!).
   - Fast screen: `ascend_nb_eval(mode="fast", only_cases="<cluster_case_ids>")` (or `ascend_nb_sweep` for discrete `blk`/tile sweeps).
   - Full Pareto gate: `ascend_nb_eval(mode="compass", run_multiseed=(promotions % 5 == 4))`.
   - Verdict: `ascend_git_verdict(action="promote"|"rollback", niche="<cluster_name>", ...)`.
4. **Phase 2 (2-Stall Dual-Model Breakthrough)**:
   - After `>= 2` stalls on a cluster, STOP tweaking constants. Call `ascend_nb_msprof(case_id=<worst_in_cluster>)` + **`ascend_parallel_evolve(niche=..., target_cases=...)`** to fork Official DeepSeek V4.1 Flash + MiniMax-M4 in parallel git worktrees and splice the winning redesign!
5. **Phase 3 (Physical Optimality Certificate)**:
   - Terminate ONLY when `optimality_certificate.physically_saturated == true` (or all clusters exhausted) and present the verified breakdown: `Actual Score`, `Max Physical Score at T_empty`, `Harvested Gain`, and `Unbreakable Floor Gap`.
