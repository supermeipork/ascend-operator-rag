# Ascend 910B4 Extreme Operator Optimization — v4.0 Machine Protocol

Whenever optimizing Huawei Ascend / CANN / AscendC / Triton-Ascend operators:

## 1. Live-Verified Ascend 910B4 + CANN 9.2.1 Silicon Truth
- **Hardware**: 20 AIC + 40 AIV (`NpuArch=2201`, Rated Freq `1650 MHz`), `192 KB UB/AIV`, `512 KB L1/AIC`, `96 MiB L2`, `1,088 GB/s` real cold-L2 HBM peak (`msprof op`), `235 TFLOPS` FP16/BF16 Cube.
- **UB Bank-Group (512B cycle)**: `+0/+32/+64/+128/+512/+1024B` collide; **`+256B` or `+768B` gives 1.82× real speedup** on dual-source Vector loops.
- **Sync Overhead**: `TQue EnQue/DeQue` is **2.53× slower** than paired `SetFlag/WaitFlag` in hot small-tile loops; `PipeBarrier<PIPE_ALL>()` adds **+35.3%** penalty.
- **DMA Granularity**: Merge GM↔UB transfers to `>= 4KB–16KB` (`16KB=643 GB/s` vs `256B=158 GB/s`); aligned `DataCopyPad >= 16KB` has 0% penalty, misaligned 256B drops to `132 GB/s`.
- **Silicon Dtype Limits**: `Ascend910B4.ini` confirms BF16 has NO native Vector math (must `Cast` → FP32 → compute → `Cast`); `vtranspose` is 16-bit only.

## 2. Mandatory v4.0 Neuro-Symbolic Machine Protocol (`ascend-rag` 10-tool MCP)
1. **Prioritize by Marginal Score Gradient**: When a `fiftyevaluation` `--opt-compass` JSON is available, call `rank_compass_headroom` FIRST to identify the highest `pts_per_us_saved` / `recoverable_total_pts` Niches and skip already-saturated (`>97.5 pts`) cases.
2. **Read Tabu List Before Editing**: Call `build_optimization_brief` so you NEVER repeat failed/rolled-back ideas.
3. **Never Guess APIs, UB Layouts, or Compiled ISA**:
   - Verify every AscendC signature/struct unit via `lookup_cann_header`.
   - Solve 192KB UB offsets + 512B Bank-Group `+256B` congruence + `EVENT_ID`s deterministically via `solve_ub_schedule`.
   - Inspect real `.o` `.text` size, stack frame, spills, and `SET_VECTOR_MASK` churn via `inspect_kernel_isa` (remote `msobjdump` on `nb`).
4. **Static Audit + Single-Variable Orthogonal Edits**: Always run `audit_ascendc_kernel` before compiling; test STRICTLY ONE hypothesis per round with `git` commit/rollback and Pass A/B/C Pareto gating.
5. **Delegate to 4 Specialized Subagents** (`~/.claude/agents/`): `silicon-diagnostician`, `kernel-architect`, `bench-gatekeeper`, `param-sweeper` — keep main coordinator context clean.
6. **Mandatory Write-Back & Zero Overfitting**: Record EVERY tested round (including `rolled_back`/`failed`) via `record_experiment`; never overfit input values (verify via `multiseed` 50×4 + `check_submit.py`).
