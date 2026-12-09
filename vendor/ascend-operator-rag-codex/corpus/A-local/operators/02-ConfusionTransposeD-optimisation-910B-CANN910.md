# ConfusionTransposeD — Optimisation Directions (separate edition)

**Package:** `ConfusionTransposeD_R6S_split_rows_910B.zip`
**Target environment (confirmed):** Ascend **910B** (`build.sh` default `COMPUTE_UNIT=ascend910b`), **CANN 9.1.0**, AIV-only, 20 template tiling keys (schMode 0–19: low 2 bits = element width 1/2/4/8 B, upper bits = layout path).
**Status:** code-grounded directions only; nothing device-timed in this VM. A/B on the 910B under CANN 9.1.0 before keeping any item.

---

## 1. What decides time on 910B for this operator

Two different operators hide under one name:

- **Copy case** (perm only moves whole contiguous blocks, incl. split-rows): pure DMA. Time = fixed overhead + burst count, exactly like ConcatD.
- **Transpose case** (last axis and one contiguous axis swap): time = DMA bursts (short, strided on one side) + the in-UB reorder — `TransDataTo5HD` for ≤4 B types, `Gather` for 8 B types, scalar `GetValue/SetValue` in the fallback. On 910B the reorder is done by the vector pipe in 32×32 tiles (`CTD_TILE_EDGE = 32`), so **tile count and per-tile scalar setup** are first-order costs, and the scalar pipe is busy: every task descriptor is decoded with division/modulo over the rank.

## 2. Path inventory as shipped (R6S)

| Path | Keys | Entry | Gate (host plan) | Notes |
|------|------|-------|------------------|-------|
| General copy | 0–3 | `ConfusionTransposeD<T>` buffered / 1-slot | fallback | TPipe + TBuf, slots 1/2/4 by task count and UB |
| General transpose | 0–3 | same class, `RunFourSlotTranspose` / `RunBuffered<true>` | fallback | 32×32 tiles, manual 4-event pipeline at 4 slots |
| FAST copy | 4–7 | `CopySmall` | total ≤ 32 KiB (`CTD_FAST_MAX_BYTES`), UB budget **5,120 B** (`CTD_FAST_UB_BYTES`), ≤32 cores, 1 task/core | Cheapest copy path: 1 DataCopyPad + 1 sync + 1 store per core, no TPipe |
| MATRIX transpose | 8–11 | `CopyMatrix` | total ≤ 256 KiB, UB ≥ 32,896 B, ≤64 cores, 1 tile/core, tile width searched 32→128 | Host-precomputed per-core task (source/target/rows/cols) |
| BUCKET copy | 12–15 | `CopyBuckets` | rank ≥ 3, ≤4 groups/core | Merges up to 4 strided row groups into one staged load |
| MATRIX_BATCH transpose | 16–18 | `CopyMatrixBatch` | ≤4 B types, tasks ≤ 192 **and ≤ cores×4**, 2 slots | Host packs each tile into one uint64; best per-tile overhead |
| DENSE transpose (8 B) | 19 | `CopyDense` | plane ≤ 64 elements (`CTD_DENSE_MAX_WORDS = 128` words) | Whole plane in UB, **one** Gather for the whole transpose |

The sample case ([2,3,4,5] fp32, perm [0,2,1,3], transpose_first) is a 120-element transpose — it lands on MATRIX or the general path depending on core count, not on any fast path.

## 3. Directions, in priority order

### P0-1. Raise the FAST copy budget: 5,120 B → 16 KiB (then test 32 KiB)
- **Where:** `CTD_FAST_UB_BYTES` in `confusion_transpose_d_tiling_data.h`; consumers are `MakeFastPlan` (host plan) and `CopySmall` / `CopyBuckets` (kernel, UB region sized by this constant).
- **Why it should win on 910B:** FAST is strictly cheaper than the general copy path (no TPipe init, no per-task event management, one sync total). Its 5 KiB budget is far below what a 910B AIV core offers; every copy point whose per-core chunk is 5–16 KiB currently pays the general path's overhead for no benefit.
- **Risk:** low–medium. `CopySmall` declares its UB tensor from this constant — raising it changes UB layout only inside the FAST kernel. Confirm no other TBuf is allocated in that kernel (there is none) and that `MakeFastPlan`'s group sizing (`CTD_FAST_UB_BYTES / rowPitch`) still caps rows correctly.
- **Verify:** copy-family points in the 32 KiB total range; check selected key is 4–7.

### P0-2. Remove the scalar-transpose fallback for small tiles (≤4 B types)
- **Where:** kernel `RunTask` in `confusion_transpose_d.h`: `(sizeof(T)==8 && !gather64) || rows*cols <= 16` → `ScalarTranspose` (scalar double loop + `MTE2_S` / `S_MTE3` sync pair).
- **Change:** for ≤4 B types, drop the `rows*cols <= 16` condition entirely (always `TransDataTo5HD`); keep scalar only for 8 B without gather.
- **Why:** 16 scalar round-trips through `GetValue/SetValue` plus two full-pipe syncs cost more on 910B than one 5HD transpose of a mostly-empty 16-lane group — the vector path already handles partial tiles by aliasing a valid row for unused lanes (see `VectorTranspose`). Scalar time also serialises the core: nothing overlaps it.
- **Risk:** low. The 5HD path is already exercised for every larger tile of the same shapes. A/B specifically on points whose tiles are frequently ≤16 elements (small last-axis dims).

### P1-1. Host-precompute task addresses for the general transpose path
- **Where:** kernel `DescribeTranspose` and `SourceRowOffset`: per task, a loop over rank with `%` / `/` per axis to decode outer coordinates, plus stride accumulation.
- **Change:** reuse the MATRIX_BATCH packing idea — host emits a packed task table (source, target, rows, cols) when `taskNum <= 192`, kernel reads one uint64 per tile. Add as a new key range only if the existing batch path cannot simply be widened (see P1-2); otherwise widen first.
- **Why it should win:** scalar division is the most expensive scalar operation on the AIV core and it sits on the critical path before every tile load. With many small tiles (large outer dims, small swapped axes), descriptor decode can rival the DMA time.
- **Verify with msprof:** `aiv_scalar_ratio` on the general transpose path should fall measurably.

### P1-2. Widen MATRIX_BATCH: tasks ≤ cores×4 → cores×8, cap 192 → 384
- **Where:** `MakeMatrixBatchPlan` in `confusion_transpose_d_plan.h`; `CTD_MATRIX_BATCH_MAX_TASKS` and the tasks array in `ConfusionTransposeDMatrixBatchTilingData` (currently 1,560 B total, `static_assert`ed).
- **Why:** batch is the best transpose path per tile (2 slots, packed tasks, 5HD reorder). Points with 5–8 tiles per core fall back to the general 4-slot path with per-task division (P1-1's cost).
- **Risk:** tiling struct grows to ~3 KB — confirm the raw tiling capacity in the CANN 9.1.0 judge staging accepts it (this is the same staging constraint that bit your LayerNormV3 package: host code is recompiled standalone; keep the change inside the existing header and update the `static_assert` and the kernel-UT tiling header together).

### P1-3. Split-rows copy: increase `copyGroupRows` where the row pitch is small
- **Where:** host plan copy-rows branch (`group` capped by 32, axis size, and UB/rowPitch) and kernel `DescribeRows` / `LoadTask<false>`.
- **Why:** R6S is the split-rows round: grouping rows turns many small strided DMAs into one multi-block DataCopyPad. The group cap is the direct burst-count knob for this family. If msprof shows MTE2-bound time with many small bursts on copy points, raise the cap and let the UB check be the guard.
- **Risk:** medium — larger groups reduce task count, which can under-fill cores when rows are few. A/B on the copy family only.

### P2-1. Rectangular transpose tile for long contiguous axes (prototype, new key)
- **Where:** general plan fixes `ubFactor = EDGE*EDGE` (32×32); `LoadTile/StoreTile/ReorderTile` are all written against `EDGE`.
- **Change:** when contiguous axis ≥ 128 and last axis ≤ 32, use a 32×128 tile (rows = last-axis dim, cols = 128). Task count drops 4×, and both the strided load and the strided store get 4× longer bursts.
- **Why last:** it touches tile geometry everywhere (UB pitch, 5HD repeat setup, Gather offsets for 8 B). Only worth it if judge transpose points have long contiguous axes; check shapes before building it.

### P2-2. DENSE (8 B) plane: 64 → 256 elements, offsets precomputed on host
- **Where:** `CTD_DENSE_MAX_WORDS = 128`; kernel `CopyDense` builds `offsetPairs` scalar, one `SetValue` per element, while MTE2 loads.
- **Why / caution:** the single-Gather design is right, but the scalar offset fill grows linearly and will eat the gain past ~256 elements unless the offsets move to the host plan (the dense plan header already computes offsets host-side for the tiling struct — reuse that). Only relevant if 8 B (int64/uint64/double) points exist above tiny sizes.

## 4. What NOT to do

- Do not raise general-path slots beyond 4: the pipelines index slots with `i & (depth-1)` and allocate 4 event IDs per event type; depth 8 needs a redesign, not a constant change.
- Do not "fix" the dense key arithmetic in tiling (`keyOffset = CTD_MATRIX_BATCH_KEY_OFFSET` + widthKey 3 = 19): it looks wrong and is actually how key 19 is formed. Touching it breaks the 8 B route.
- Do not use CANN features beyond 9.1.0's AscendC surface already in the package (DataCopyPad ext params, TransDataTo5HD, Gather, manual HardEvent flags are all 9.1.0-safe; keep it that way for the judge build).

## 5. A/B protocol (910B, CANN 9.1.0)

1. Build: `bash build.sh -j4` (default soc ascend910b), `-u`, then `-e` on device 0. All green before timing.
2. Separate the point families before measuring: copy vs transpose, by element width, and by which key each point selected (log the key host-side during testing). Averages across families hide everything.
3. ≥20 runs, medians, keep only if target family improves >3% with no >3% regression elsewhere.
4. msprof checks: `aiv_scalar_ratio` for P0-2 / P1-1, `aiv_mte2_ratio` burst behaviour for P0-1 / P1-3, vector-pipe utilisation for P2-1.
