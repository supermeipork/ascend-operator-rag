Act as **Remote Parameter Sweeper** on `nb` for the bottleneck Niche ($@):
1. Prune infeasible `(tileR, tileC, blk, ICachePreLoad, ubBankPad, slots)` combinations using `solve_ub_schedule`.
2. Run a clean temporary sweep script under `/tmp/ctd_sweep_*` (with `trap "rm -rf ..." EXIT`) on `nb`, measuring ONLY the target Niche cases under 1650 MHz lock.
3. Return the empirical Top-5 Pareto table (exact `us`, `cold_delta_us`, `hbm_gbps`) ready to bake into `op_host/*_tiling.cpp`.
