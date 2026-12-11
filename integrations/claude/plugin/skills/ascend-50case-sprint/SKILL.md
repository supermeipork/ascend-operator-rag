---
name: ascend-50case-sprint
description: >-
  Use for pushing a 50-case Huawei Ascend 910B4 (CANN 9.2.1) operator (such as ConfusionTransposeD)
  to physical silicon limits using `fiftyevaluation` (`judge_npu.py --opt-compass --calibrate-floor`),
  passwordless `ssh nb`, 7-file whitelist discipline, MAP-Elites niche decomposition, and v4.0 silicon MCP tools.
---

# Ascend 910B4 50-Case Extreme Sprint Playbook (v4.0 Machine Mode)

## Unbreakable Invariants
1. **7-File Whitelist Only**: ONLY modify the 7 editable operator files (`op_host/*_{def,infershape,tiling}.cpp`, `op_kernel/*.{cpp,h}`). NEVER touch `fiftyevaluation/harness/*`, `data/*`, `runner/*`, `build.sh`, or `CMakeLists.txt`.
2. **Exact Scoring Objective**: `score = (1/50) * sum(100 / (1 + max(0, log_1.5(t_i / T_i))))`. Always prioritize cases by **`rank_compass_headroom`** (marginal score gradient `pts_per_us_saved` & `recoverable_total_pts`), NOT raw microseconds!
3. **Zero-Guesswork Neuro-Symbolic Split**:
   - Use `inspect_kernel_isa` (remote `msobjdump`) to measure exact `.text` bytes, stack frames, spills, and `SET_VECTOR_MASK` churn before and after edits.
   - Use `solve_ub_schedule` to compute provably conflict-free 192KB UB offsets (`mod 512B` Bank-Group `+256B` shift) and `EVENT_ID`s.
   - Use `param-sweeper` subagent to batch-sweep `(tileR, tileC, blk, ICachePreLoad, bankPad)` on `nb` instead of manual guessing.
4. **4-Stage Verification Funnel (Mandatory Per Round)**:
   - **Stage 0 (0.05s)**: `audit_ascendc_kernel` + 7-file whitelist check.
   - **Stage 1 (12s)**: Remote `rsync` + build + `inspect_kernel_isa` (reject immediately if micro-kernel gains stack frame or `.text` jumps >15%).
   - **Stage 2 (15s)**: Fast filtered bench `python3 harness/judge_npu.py --only <niche_case_ids>` on `nb`.
   - **Stage 3 (60s, Promotion Gate)**: `python3 harness/check_submit.py` + `python3 harness/judge_npu.py --opt-compass --calibrate-floor --out-json ...`.
5. **Multi-Objective Pareto Promotion**:
   - Promote ONLY if: `check_submit` PASS + `50/50` accuracy PASS + `score` gain `> +0.05` (above `σ=0.08us` noise) + **Pass B Cold-ICache non-regressing (`<= +0.08us`)** + **Pass C Cold-L2 HBM non-regressing (`<= -1.5%`)**.
   - Every 5 promotions (and before final signoff): run 50×4 `multiseed` gate (`monotonic_idx, seed_1337, seed_2026, extremes`) to guarantee 0% value overfitting.
6. **Mandatory Memory & Anti-Collapse**:
   - Commit every promoted champion via `git commit`; revert every rejected candidate via `git reset --hard`.
   - Call `record_experiment` on **EVERY** round (`success` and `rolled_back` with exact `failure_reason`).
   - After **3 consecutive stalls** on a niche, enter **Breakthrough Anti-Prior Mode**: ignore generic `ops-nn` templates, inspect raw `msobjdump` + `msprof`, and redesign the algorithm/schedule structure (e.g., eliminate residual `TQueBind` in `COPY_BIG`, fix 16-row `TransDataTo5HD` 512B stride aliasing, change split axis, or add `constexpr` hot-case dispatch).

## Recommended Multi-Agent Orchestration
Delegate to the 4 specialized subagents in `~/.claude/agents/` to prevent context rot:
1. `silicon-diagnostician` → runs `--opt-compass` + `rank_compass_headroom` + `inspect_kernel_isa` → outputs 1-page Silicon Autopsy.
2. `kernel-architect` → reads Autopsy + `build_optimization_brief` (Tabu List) → applies **1 orthogonal patch**.
3. `bench-gatekeeper` → runs 4-stage funnel + Pareto check + `git` commit/reset + `record_experiment`.
4. `param-sweeper` → sweeps discrete tiling/launch constants on `nb` in batch and returns optimal lookup tables.
