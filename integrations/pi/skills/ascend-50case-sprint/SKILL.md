---
name: ascend-50case-sprint
description: >-
  Push a 50-case Huawei Ascend 910B4 (CANN 9.2.1) operator (e.g. ConfusionTransposeD) to physical
  silicon limits using fiftyevaluation (--opt-compass --calibrate-floor), passwordless ssh nb,
  7-file whitelist discipline, MAP-Elites niche optimization, and direct 10-tool ascend-rag MCP.
---

# Ascend 910B4 50-Case Extreme Sprint Playbook (Pi v4.0 Machine Mode)

1. **Phase 0 — Silicon Autopsy (Before Editing Anything)**:
   - Run `judge_npu.py --opt-compass --calibrate-floor --out-json /tmp/base.json` on `nb`.
   - Call `rank_compass_headroom("/tmp/base.json")` to get exact marginal score gradients (`100/(1+max(0,log_1.5(t/T)))`), Pass B cold-ICache delta, Pass C cold-L2 HBM %, and Niche buckets.
   - Call `inspect_kernel_isa` on compiled `.o` artifacts on `nb` to record champion `.text` bytes, stack frames, and spills.
2. **4-Stage Verification Funnel (Per Single-Variable Round)**:
   - **Stage 0 (0.05s)**: 7-file whitelist + `audit_ascendc_kernel`.
   - **Stage 1 (12s)**: `rsync` 7 files to `nb` → build → `inspect_kernel_isa` vs champion (reject immediately on micro-kernel stack frame >0 or >15% `.text` bloat).
   - **Stage 2 (15s)**: Fast niche filter `judge_npu.py --only <niche_cases>` on `nb`.
   - **Stage 3 (60s)**: `check_submit.py` + `judge_npu.py --opt-compass --calibrate-floor` + Pareto check (`score gain >= +0.05`, Pass B cold-ICache `<= +0.08us`, Pass C cold-L2 `<= -1.5%`). Run `multiseed` 50×4 every 5 promotions.
3. **High-Leverage 3.28us Micro-Kernel Tactics**:
   - Keep `MICRO/COPY_SINGLE` `.text` <= 3.5 KiB with 0 stack frame & 0 `TPipe`.
   - Eliminate residual `TQueBind` in `COPY_BIG` in favor of bare-UB double-buffer `SetFlag/WaitFlag`.
   - Verify 16-row `TransDataTo5HD` / `GatherMask` UB offsets via `solve_ub_schedule` (`+256B mod 512B`).
   - Use remote batch parameter sweeps on `nb` instead of manual guessing.
4. **Anti-Collapse & Mandatory Write-Back**:
   - Always `git commit` promotions or `git reset --hard` rollbacks, and call `record_experiment` on EVERY round.
   - After 3 consecutive stalls on a niche, switch to **Breakthrough Anti-Prior Mode** (`/breakthrough`): ignore generic `ops-nn` templates and redesign structure from raw `msobjdump` + `msprof` + silicon laws.
