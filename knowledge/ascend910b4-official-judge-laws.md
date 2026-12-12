# Ascend 910B4 (CANN 9.1.0) Official Judge Binary Laws & dav-c220 Transpose Primitives

## 1. Empirically Proven Official Judge Laws (9 Controlled Probes @ 1/6000 us Resolution)
All values verified live on `cannjudge.cn` (Ascend 910B4, CANN 9.1.0, `LD_AUDIT=/judge/observer.so`):

1. **Zero-Instruction Launch Floor**:
   - Empty `return;` kernel (`1-TPL`, `16B` TilingData, `KERNEL_TYPE_AIV_ONLY`, no `.AutoContiguous()`): `c0 = 3.3733 us` (local `nb` `msprof` empty floor = `0.5833 us`; ACL/RTS runtime delta = `2.790 us`).
2. **`KERNEL_TYPE_AIV_ONLY` Saves ~0.10 us/case**:
   - Probe 6 (with `KERNEL_TYPE_AIV_ONLY`): `c0 = 3.8168 us` vs Probe 9 (without `KERNEL_TYPE_AIV_ONLY`, MIX default): `c0 = 3.9200 us` (`+0.103 us` penalty for MIX!). Always set `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` on vector-only kernels.
3. **Removing `.AutoContiguous()` Saves ~0.065 us/case**:
   - Probe 3 (OFF): `vis_sum = 21.510 us` vs Probe 4 (ON): `vis_sum = 21.837 us` (`+0.327 us` across 5 cases). For contiguous ND tensors, omit `.AutoContiguous()` in `op_def.cpp`.
4. **Compact `ASCENDC_TPL` (6-10 Slots) Beats Both No-TPL and 22-Slot Bloat**:
   - Compact `ASCENDC_TPL` avoids GM scalar tiling-key reads on hot micro-cases (`Probe 6 = 3.817 us` vs `Probe 8 No-TPL = 3.874 us`), while bloating to `22` TPL binaries (`e463e8f`) slows official compile+judge to `5m 37s` and regresses `vis_sum` to `19.204 us`.
5. **Host-Precomputed `uint32_t` Offset Table + Single `Gather` + `+256B` Bank-Group Offset Is World-#1 on Small Transposes**:
   - Probe 7 (`in=+0`, `out=+768` [+256 mod 512], `off=+1536`, 1 `Gather` vector op, zero `PIPE_ALL`) achieved **`vis_sum = 17.4967 us`** (`c0=3.760, c1=3.427, c2=3.457, c3=3.487, c4=3.367`), beating ALL 752 teams on the official leaderboard (`#1 phdexe = 17.967 us`, `#5 zzzz = 17.560 us`, `vis_avg = 90.25/100`)!
   - NEVER use scalar element loops on `>= 64` elements (`c0` scalar = `5.233 us` vs `Gather = 3.760 us`, `-1.473 us`!).
6. **Direct `__gm__` Scalar + `ENTIRE_DATA_CACHE` `dcci` Refuted (Tabu)**:
   - Live `nb` micro-lab proved `k_gm_direct_c0 + ENTIRE_DATA_CACHE dcci = 2.653 us` vs UB `DataCopy = 1.160 us` (2.3x slower). NEVER bypass UB DMA with full-cache `dcci` on 910B4.
7. **L2 Cache Is 168 MiB (`Ascend910B4-1.ini`), NOT 96 MiB**:
   - All 2-4 MB tensors (`c31` 4MB, `c32` 2MB, `c33` 2MB) are **100% L2-resident** across warmup/iters! Tile for 40-AIV balanced L2 bandwidth (`>= 16 KB` aligned bursts + `+256B` UB bank offset), NOT cold-HBM micro-tiles.
8. **`sizeof(TilingData) <= 512 B` Law**:
   - Orthogonal Probes 7 vs 10 (`6-TPL`, `512 B` vs `4,128 B`): `17.497 us` vs `18.830 us` (`+1.333 us` on 5 cases = `-13 pts` across 50 cases!). Always keep `sizeof(TilingData) <= 512 B` and never cross 512 B.
9. **Per-Dtype `DTYPE_X` Fatbin Dead-Code Elimination Law**:
   - CANN `opc` compiles a separate `.o` binary per registered input dtype (`-DDTYPE_X=half/float/bfloat16_t/int8_t/...`). Without `if constexpr` `DTYPE_X` gating, heavy fp32/int8/fp16 kernels bloat ALL 11 `.o` binaries to `33 KB` and add **`+0.20..0.31 us/case`** even on tiny 200 B kernels! Gating with `DTYPE_X` shrinks 10/11 `.o` binaries to `1.5–3.5 KB` and immediately cuts `c3` (`3.900 -> 3.593 us`) and `c4` (`3.747 -> 3.503 us`).
10. **Zero Scalar `__gm__ tiling` Read on Hot Tiny Kernels + `0 B` User Stack Isolation**:
    - Reading `hdr[0]` from `__gm__ tiling` before `DataCopy` stalls scalar pipe `~250–350 ns` on cold GM DCache miss. Compile-time-folded `ASCENDC_TPL` slots with raw `tiling` = offset-0 Gather table avoid this completely.
    - NEVER place heavy `Vnchwconv` (`uint64_t[16]` arrays) inside the same TPL symbol as tiny cases (`ccec` ignores `static [[gnu::noinline]]`, bloating `.text > 16 KiB` with `1,776 B` user stack and `254` spills).
11. **`+32 B` UB Row Padding (`dstStride = 1`) Breaks 512 B Bank-Group Collisions in `Gather`**:
    - On `c31` (`32x32768 fp32`, `32x128` 16KB tile), unpadded `512 B` UB row stride hit 100% 512B bank-group conflict (`21.15 us`, `18.23 us AIV`). Changing ONE parameter (`DataCopyParams.dstStride = 1`, `512 B -> 544 B`) gave a **3.31x AIV speedup (`6.47 us`, `4.64 us AIV`, `1,807 GB/s` L2!!)**.
12. **Binary-Tree Vector `Adds` (`log2(N)` 5-line loop)**:
    - Generates Gather byte-offset tables on-chip in `~0.03 us` (hidden behind MTE2) using `Adds<int32_t>` + `PipeBarrier<PIPE_V>()`: **18x–26x faster** than scalar loops (`c18: 26.3 -> 1.41 us`, `c20: 34.9 -> 1.34 us`), and a 5-line loop replaces 44 inlined `Adds` calls to cut `.text` by 3.5x.
13. **CANN 9.1.0 1:1 Local↔Official Transfer Law (5-Point Staircase Proof, `sid=6b1d626a85ad43bbe0fdf7b8`)**:
    - Tested 5 deterministic compute staircases on `c0..c4` (`1.21 / 4.10 / 10.09 / 22.29 / 40.34 us` local CANN 9.1.0 `msprof` @ 1650 MHz vs `3.913 / 6.563 / 12.867 / 24.904 / 42.849 us` official `cannjudge.cn`):
      - **Exact 1:1 Silicon Clock Parity**: `slope = 0.995` (`R² = 0.99993`), proving both run at rated `1650 MHz`.
      - **Exact Transfer Law**: `t_official = t_local_blocked_ev + 2.74 us = t_local_msprof + 2.58 us` (`MAE = 0.08 us` across `1..43 us`!).
      - **Zero-Host-Bubble STARS Timing**: Enqueuing a `~6 ms` D2D stream blocker before `6 x (ev_s[i], aclnn, ev_e[i])` eliminates `nb` virtualized CPU launch bubbles (`18 us -> 1.06 us`) and evaluates all 50 cases in `< 5 s` without `msprof`.
      - **Real On-Silicon Warm-L2 PureCopy Floors (`tbest_real_floor_50.json`, CANN 9.1.0)**: `Empty 1c = 0.600 us` (`3.373 us` official), `Empty 40c = 1.100 us`, `c31 (4 MiB) = 4.303 us` (`6.70 us` official-eq, `~1,950 GB/s` warm-L2!), `c32/c33 (2 MiB) = 3.393 us` (`5.79 us` official-eq).
      - **Official Cluster Variance Law**: Identical `v8.5` binary scored `75.25` vs `71.88` (`±3.4 pts`) across two official runs; confirm true peaks with 2–3 runs on the same commit.
      - **Zero-Friction CANN 9.1.0 Install on Ephemeral 2h `nb` Pods**: Pure `Ascend-cann-toolkit_9.1.0` (1.2 GB, ZERO `910b-ops` needed, tail fallback to 9.2.1 `lib64` ONLY for `libacl_dvpp*.so`) installs in `195s` cold / `< 0.5s` warm via `fiftyevaluation/tools/ensure_cann910.sh`.
14. **CRITICAL Official Multi-Core Launch Penalty Law (Proven via `sid=6b1d686a85ad43bbe0133b42`, `blk=1/4/8/32/40`)**:
    - Identical 1-core work with `SetBlockDim = 1 / 4 / 8 / 32 / 40` on `c0..c4`:
      - Local `nb` `parity`: `1.13 / 1.09 / 1.23 / 2.00 / 2.28 us` (`+0.035 us/core` above 4).
      - **Official `cannjudge.cn`**: **`3.930 / 3.707 / 4.313 / 8.893 / 9.660 us`** (**`blk <= 4` is FREE, `blk > 4` pays `+0.17 us/core` total = `+0.135 us/core` EXTRA above `nb`!**).
      - At `blk=32`, official pays **`+4.26 us`** MORE than `nb`; at `blk=40`, official pays **`+4.86 us`** MORE than `nb`!
    - **Exact 2-Law Official Transfer Model**: `t_official = t_blocked_ev + 2.63 + 0.135 * max(0, block_num - 4)` us (verified against 3-run official `v8.10` mean `vis_avg=82.85` vs local `83.06`, and `blk=1/4/8/32/40` within `0.15 us`!).
    - **MASSIVE OPTIMIZATION IMPLICATION**: On `c31/c32/c33` (2–4 MiB) and `c16/c29/c30` (8–64 KiB), NEVER blindly set `blk=40`! Sweep `blk in {4, 8, 12, 16, 20, 32, 40}` under the 2-Law Official Model — `blk=4` is FREE on official, and `blk=12..20` can beat `blk=40` by **`2–4 us`** on official `cannjudge.cn`!

## 2. Critical ISA Guardrail: `arch32` (`dav-c220` / 910B4) vs `arch35` (Ascend 950)
- `official_transpose` `arch35` reference code uses `Reg::Gather` and `SimtTranspose` which **DO NOT EXIST on Ascend 910B4 (`dav-c220`)**!
- Valid 910B4 (`dav-c220`) hardware transpose primitives:
  1. `AscendC::Gather(dst, src, srcOffset, 0, count)` (16-bit & 32-bit UB-to-UB vector gather; pair with `+256B` bank-group offset between `src` and `dst`).
  2. `AscendC::TransDataTo5HD` / `Vnchwconv` (16x16 b16 & 16x32 b8 hardware transpose; note b16 requires `repeatTimes >= 2` or 2x16 tiles for safe 910B4 execution).
  3. 32B-aligned `DataCopy` (zero-compute for `IDENTITY_COPY` and 32B-inner-block `BLOCK_2D_T`).
  4. Register-only 64-bit SWAR butterfly transpose (`c3` 16x8 int8: zero `PIPE_ALL`, paired `MTE2_S` / `S_MTE3`, `3.487 us` verified!).
  5. Always run `mssanitizer -t memcheck,synccheck` on CANN 9.1.0 before official submit to eliminate hidden-case `Runtime Error`.
