Run a read-only **Silicon Autopsy** (do NOT edit any operator source files):
1. Call `rank_compass_headroom` on the latest `fiftyevaluation` `--opt-compass --calibrate-floor` JSON on `nb` (or run it if none exists).
2. Call `inspect_kernel_isa` on compiled `.o` artifacts on `nb` to inspect per-`schMode` `.text` bytes, 16KiB ICache fill %, stack frame bytes, GPR spills, and `SET_VECTOR_MASK` churn.
3. Call `build_optimization_brief` on the Top-2 highest-gradient bottleneck cases to pull the RAG Tabu List.
4. Return ONLY a crisp <=35-line Silicon Autopsy: Total score, Pass B/C worst deltas, Top-5 score-gradient targets, ISA alerts, saturated cases to skip, and active Tabu List.
$@
