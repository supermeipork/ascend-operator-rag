---
name: ascend-50case-sprint
description: >-
  Push a 50-case Huawei Ascend 910B4 (CANN 9.2.1) operator (e.g. ConfusionTransposeD #2323) to physical
  silicon limits using native atomic tools (`ascend_nb_eval`, `ascend_git_verdict`), fiftyevaluation
  (`--opt-compass --calibrate-floor`), passwordless `ssh nb`, 7-file whitelist, and 10-tool ascend-rag MCP.
---

# Ascend 910B4 50-Case Extreme Sprint Playbook (Pi v4.1 Machine Mode)

Full 50-case shape/dtype/perm/tolerance reference lives in `references/cases50.md` (strictly shape/geometry metadata — NEVER overfit input values!).

## Physical Anatomy of the 50 Cases (ConfusionTransposeD #2323)
- **45/50 Micro Cases (90% of total score!, `<= 8,192` elems, 39 cases `<= 720` elems, `tbest ≈ 3.28–3.54 µs`)**:
  - Identity/reshape-only (`13, 14, 22, 34, 35, 40, 42, 46, 47`) and tiny 2D–5D transposes (`0..12, 15..21, 23..28, 36..39, 41, 43..45, 48, 49`).
  - **Physics**: `3.28 µs = 5,412 cycles @ 1650 MHz`. Dominated by **`.text <= 3.5 KiB` cold ICache, 0 stack frame, 0 `TPipe`, `blk=1` single-core launch, and zero scalar division**.
- **2/50 Medium Cases (`64 KB`)**: `case 29` (`fp32 (128,128) tf=false`), `case 30` (`fp16 (256,128) tf=true`).
- **3/50 Large Cases (`2–4 MiB`, 98.5% of total bytes, `tbest ≈ 7.13–10.99 µs`)**:
  - `case 31`: `fp32 (256,128,32) -> (32,256,128)` (`4 MiB`, `perm=[1,2,0]`, `tf=false`)
  - `case 32`: `fp16 (64,256,64) -> (64,64,256)` (`2 MiB`, `perm=[0,2,1]`, `tf=true`)
  - `case 33`: `int8 (128,128,128)` (`2 MiB`, `perm=[1,2,0]`, `tf=false`)
  - **Physics**: Dominated by **Cold-L2 HBM bandwidth (`1,088 GB/s`), 512B UB Bank-Group `+256B` stride alignment (`1.82×`), HBM Row-Buffer coalescing, and 40-AIV load balance**.

## Daily Interactive Workflow Inside `pi`
1. **Start Sprint**: Run `/sprint-go` (or manually call `ascend_nb_eval(mode="compass")` → `ascend_git_verdict(action="promote", ...)` to anchor baseline).
2. **Phase 0 Autopsy**: Inspect `top_5_targets` returned by `ascend_nb_eval` + call `inspect_kernel_isa` on `nb` `.o` files. Skip any case `> 97.5 pts` (saturated).
3. **Single-Variable Orthogonal Loop**:
   - Call `build_optimization_brief` (read Tabu List!) + `lookup_cann_header` + (if touching UB) `solve_ub_schedule`.
   - Apply **STRICTLY ONE minimal hypothesis** within the 7 whitelisted files.
   - Fast screen: `ascend_nb_eval(mode="fast", only_cases="<niche_ids>")`.
   - Full Pareto gate: `ascend_nb_eval(mode="compass", run_multiseed=(promotions % 5 == 4))`.
   - Verdict: call `ascend_git_verdict(action="promote" | "rollback", niche=..., hypothesis=..., failure_reason=...)`.
4. **Anti-Collapse Breakthrough**: When `breakthrough_mode_triggered: true` (`>= 3` stalls on a niche), run `/breakthrough` — ignore generic `ops-nn` templates, inspect raw `msobjdump` + `msprof`, and redesign structure.
5. **Quota Resilience**: If a `work2api` model hits 503/quota, auto-failover switches seamlessly to the next healthy pool at `thinking=max` (or press `/sprint-failover` / `Ctrl+P`).
