# Ascend 910B4 + CANN 9.2.1 Micro-Kernel Floor-Peeling & Cluster-Harvest Empirical Truth

> Verified directly on live Ascend 910B4 (`NpuArch=2201`, 40 AIV / 20 AIC, 1650 MHz, `CANN 9.2.1`) using `msprof op` (`task_us`, `aiv_us`, `stars_overhead_us`) and `llvm-objdump -d` (`elf64-hiipu`).

## 1. Exact Empty-Kernel Launch & ABI Floor (`T_empty`)
Measured across repeated warm `msprof` runs on `ConfusionTransposeD`:
- **Empty `return;` kernel (`KERNEL_TYPE_AIV_ONLY`, `.text = 100 B` / 25 insns)**:
  - Total task time: **`0.987–1.010 µs`** (`iter_durations_us = [0.94..1.08 µs]`)
  - **`aiv_us = 0.461–0.463 µs`** (`~760 cycles @ 1650 MHz`)
  - **`stars_overhead_us = 0.526–0.544 µs`** (`~870–898 cycles @ 1650 MHz`)
- **BiSheng Mandatory ABI Prologue (`llvm-objdump -d` proof)**:
  - Even a literal empty `return;` emits `ADD X30, X29, #1928; SUB X1, X30, #1936; LD [PARA_BASE+16]; ST [X1]; DCCI X15, #1; END`.
  - Therefore `1,936 B` stack frame is BiSheng's constant ABI overhead, **NOT user stack**. Always compute `user_stack_bytes = max(0, raw_stack_bytes - 1936)`.
- **Mandatory `REGISTER_TILING_DEFAULT` Contract**:
  - Removing `REGISTER_TILING_DEFAULT(TilingData)` compiles cleanly (`89 KB`) but causes immediate `GetWorkspaceSize` ACL Runtime Error on CANN 9.2.1. Never strip `REGISTER_TILING_DEFAULT`.
- **`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` Removal Ablation = ZERO GAIN**:
  - Verified live via `ascend_floor_peel`: removing `KERNEL_TASK_TYPE_DEFAULT` yields `c1: -0.017 µs`, `c46: +0.010 µs` (pure `±0.02 µs` noise) because CANN 9.2.1's `ascendc_compile_kernel.py` hardcodes `--cce-aicore-arch=dav-c220-vec --cce-aicore-only -DONE_CORE_DUMP_SIZE=1024`.
  - Therefore `T_empty ≈ 0.99–1.01 µs` (`aiv ≈ 0.46–0.49 µs` + `stars ≈ 0.51–0.53 µs`) is a **provably unbreakable CANN 9.2.1 runtime/ABI floor** within the 7 editable files.

## 2. Verified Micro-Kernel Anti-Patterns & Positive Levers
- **Pure Scalar GM Load/Store + `DataCacheCleanAndInvalid` (`DCCI`) = STRICTLY SLOWER**:
  - `case 42 ([1] fp32)`: `1.327 µs` vs UB `DataCopyPad` `0.987 µs` (`+340 ns` penalty from GM cache-line writeback).
  - `case 46 ([16] fp32)`: `1.137 µs` vs UB `DataCopyPad` `1.000 µs` (`+137 ns` penalty).
  - **Rule**: Never replace UB `DataCopy`/`DataCopyPad` with scalar GM load/store + `DCCI` on 910B4.
- **Trailing `SetFlag/WaitFlag<MTE3_MTE2>` in Single-Shot Micro Kernels = DEAD WEIGHT**:
  - Single-shot copy/transpose kernels that do not loop back to `MTE2` waste `40–80 ns` on an unneeded trailing `MTE3_MTE2` sync. Removing it keeps `100% Pass` and reaches `0.967–0.987 µs` (hitting the exact empty-kernel floor).
- **Multi-Core STARS Fanout Backfire (`blk > 1` on `<= 64 KB` tensors)**:
  - Launching `blk = 2..8` on `2–64 KB` tensors inflates `stars_overhead_us` from `~0.53 µs` to `~0.95–1.10 µs` (`+0.4–0.6 µs` pure launch tax).
  - **Rule**: For `bytes <= 64 KB`, prefer `blk = 1` (single-core UB vectorized path) unless single-core compute exceeds `+0.55 µs` (empirically sweep `blk = 1` vs `2` via `ascend_nb_sweep`).
- **Scalar UB Loops (`msprof scalar_ratio = 47%–73%`)**:
  - Micro transposes (`60–672` elems) using scalar element loops (`for i: dst[map[i]] = src[i]`) run at `aiv_us = 0.85–1.25 µs` (`+0.40–0.80 µs` = `+660–1,320 cycles` above the `0.461 µs` AIV floor!).
  - **Rule**: Replace scalar UB permutation loops with hardware Vector ops:
    1. `VNCHWCONV` / `TransDataTo5HD` (16×16 1-insn transpose for 2B/1B/4B);
    2. `Gather` (uint32 UB byte-offset table, 1 vector instruction per 64 FP32 / 128 FP16 elements);
    3. `GatherMask` (for strided/interleaved channel permutations);
    4. Aligned 32B `DataCopy` block-stride instead of per-element scalar loops.

## 3. Proven 5-Hour Marathon Discoveries & Anti-Overconfidence Rules
- **Compile-Time-Folded Zero-GM-Tiling-Read Exact Micro Kernels (`SCH_MODE_12..21`, `.text = 292–1,336 B`, 0 spills)**:
  - Verified on `ConfusionTransposeD` (`2c37fa0` / `c1f0e3f`): folding shape/stride constants into dedicated `tiling_key` kernels eliminates GM tiling reads and dispatch chains (`c1: 1.33 → 1.18 µs`, `c43: 1.66 → 1.39 µs`, `+0.49` drift-free pts).
- **Anti-Overconfidence Rule on `Gather` (`LocalTensor<uint32_t> srcOffset`)**:
  - NEVER close `Gather` analytically on the assumption that building `srcOffset` on AIV scalar core is slow! **Host tiling time is FREE (0 device cycles)** — precompute the `uint32_t` UB byte-offset table on Host inside `tilingData` (e.g. `120 × 4B = 480 B`) → 1-burst `DataCopy` from GM tiling buffer into UB → 1–2 hardware Vector `Gather` instructions (`~15 cycles`)!
- **Cold-Launch Reality (`warmup=0` single-process)**:
  - Even a 1-element `1,820 B` copy (`c14`) shows `+0.78 µs` cold delta under `warmup=0`; genuine cold-launch gains come from collapsing `blk = 8 → 4` (`c30: 7.42 → 6.23 µs`, `-1.19 µs`), NOT chasing the constant `+0.6–0.8 µs` single-process context floor.

## 4. Root-Cause Cluster Harvest Principle (Why Single-Case Edits Stall)
- In a 50-case equal-weight benchmark (`2.0 pts/case`), optimizing a single micro case by `-0.3 µs` moves total score by only `+0.08–0.15 pts` — barely above the `±0.05 pts` hardware jitter floor, causing false Pareto rejections and slow convergence.
- **Cluster Harvest Law**: Always partition non-saturated cases into **4 Orthogonal Physical Clusters** and optimize an **entire cluster (3–8 cases sharing one root cause)** per compile cycle:
  1. `cluster_multicore_backfire` (`blk > 1` on small/medium tensors `<= 64 KB`);
  2. `cluster_scalar_micro_excess` (`blk == 1` micro cases with `raw_us - T_empty >= 0.25 µs`);
  3. `cluster_icache_spill_rot` (kernels with `.text > 8 KiB` or `spills > 50` or `user_stack > 0`);
  4. `cluster_hbm_large` (large `>= 1 MiB` cases bound by `1,088 GB/s` Cold-L2 HBM + 512B Bank-Group `+256B` + 40-AIV balance).
- **Physical Optimality Certificate**: True physical optimality on a given CANN runtime is reached when:
  - Phase 0.5 `ascend_floor_peel` has verified `T_empty` and exhausted all global ABI/launch levers;
  - Every small/medium case has `raw_us - T_empty <= 0.15 µs` (`<= 250 cycles` real work);
  - Every large case achieves `>= 85%` of `1,088 GB/s` Cold-L2 HBM peak (or proven byte-transpose Vector ceiling).
