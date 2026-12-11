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

## Physical Anatomy of the 50 Cases (Pi v6.0 3-Axis True-Platform 100-Point Map)
- **Live CANN 9.2.1 Empty-Kernel Floor (`T_empty`)**: `1.007 µs` = `0.515 µs` STARS + `0.492 µs` BiSheng ABI (`1,936 B` constant `X29/X30` frame + `DCCI`).
- **THE HIDDEN `84 → 100` REAL-PLATFORM LEVER (`Axis B: cluster_cold_icache_wall`, `+15.37 pts` at stake!)**:
  - Real official platform runs **5 iterations** (`platform_meta.json`: `iterations=5`), NOT 40 warmups!
  - R14 suffers **`+0.63 ~ +1.46 µs` Cold-ICache miss (`cold_icm = 17%–29%`, mean `+0.82 µs`)** across `case 0,1,2,3,4,16` — which was baked into the fixed `+2.58 µs` local calibration offset!
  - **Attack**: Shrink micro `.text < 1.5 KiB`, eliminate `97 KB × 11` fatbin / redundant template bloat, eliminate `schMode_4` (`13.2 KiB` / `743 spills`), and drive `mean_cold_delta_us` from `+0.82 µs → <0.15 µs`!
- **Axis A — `cluster_multicore_backfire` (`blk = 2..8` on `2–64 KB` tensors, 6 cases = `+3.36 pts`)**:
  - `c30 (64KB, blk=8)`, `c20 (blk=3)`, `c18 (blk=4)`, `c29 (64KB, blk=8)`, `c16 (blk=2)`, `c26 (blk=4)`.
  - **Attack**: Collapse to `blk = 1` single-core vectorized UB path (or sweep `blk = 1 vs 2` via `ascend_nb_sweep`) in ONE batch round!
- **Axis A — `cluster_scalar_micro_excess` (`blk = 1` with `raw_us >= T_empty + 0.25 µs`, ~19 cases = `+5.99 pts`)**:
  - Top targets: `c49, c11, c38, c19, c43, c17, c41, c15, c0, c28, c6, c36, c39, c44, c1...`
  - **Attack**: Batch-vectorize `4–6` cases per round using `VNCHWCONV` (16×16 1-insn transpose), `Gather` (uint32 byte-offset table in UB), `GatherMask`, or aligned 32B `DataCopy` block-stride + remove trailing `MTE3_MTE2` sync!
- **Axis C — `cluster_hbm_large` (`c31/c32/c33` Cold-L2 HBM ONLY `34%–52%` of `1,088 GB/s` = `+3.60 pts`)**:
  - `c31 (4 MiB fp32: 52.4%)`, `c32 (2 MiB fp16: 42.2%)`, `c33 (2 MiB int8: 33.8%)` — NEVER treat `c31` as saturated based on warm L2!
  - **Attack**: Split bloated `schMode_4` (`13.2 KiB / 743 spills`), optimize 40-AIV load balance, `+256B mod 512` UB bank layout, and HBM coalescing to push Cold-L2 HBM `>= 80%`!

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
