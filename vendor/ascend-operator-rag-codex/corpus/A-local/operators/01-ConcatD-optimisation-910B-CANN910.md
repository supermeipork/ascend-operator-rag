# ConcatD — Optimisation Directions (separate edition)

**Package:** `ConcatD_round5_tiny_dispatch_1236787.zip`
**Target environment (confirmed):** Ascend **910B** (`build.sh` default `COMPUTE_UNIT=ascend910b`), **CANN 9.1.0**, AIV-only kernel, AscendC template tiling keys (`ASCENDC_TPL`, schMode 0/1/2/3 = generic / STATIC / STREAM / TINY).
**Status of this document:** code-grounded directions only. Nothing here is device-timed in this VM (no NPU, no CANN). Every item must be A/B-tested on the 910B under CANN 9.1.0 before it is kept.

---

## 1. What this operator is, on 910B

A byte-preserving concat: no arithmetic, no vector compute. On 910B the time of a test point is therefore decided by exactly three things, in this order for small points:

1. **Launch + fixed kernel overhead** (tiling-data load, `ListTensorDesc` setup, syncs) — dominates below ~4 KiB.
2. **Number and length of DMA bursts** (MTE2 load / MTE3 store) — dominates in the middle range.
3. **Core count actually used and longest-core bytes** — dominates for large points.

Vector-pipe optimisation, bank conflicts and precision are irrelevant here: there is no strided vector access and no conversion (kernel works on `uint8_t` throughout, `concat_d.h`).

## 2. Path inventory as shipped (round 5)

| Path | Key | Entry | Gate (host, `concat_d_plan.h`) | Cost profile |
|------|-----|-------|--------------------------------|--------------|
| TINY | 3 | `CopyTinyTwoSpans` | mode STATIC_FLAT / FLAT_MERGED, outer=1, **exactly 2 inputs**, both non-empty, total ≤ 4 KiB (static gate) | Cheapest: reads only the packed `rowAlign` uint64 (`GET_TILING_DATA_MEMBER`), no TPipe, no tiling struct, 2 loads → 1× MTE2_MTE3 sync → 1 store if first width is 32 B-aligned, else 2 stores |
| STATIC | 1 | `CopySmall` → `CopyStaticRange / CopyBuckets / CopyTwoSpans / CopyStaticTile` | blocks=1, ≤4 inputs, total ≤ 4 KiB | No TPipe, direct VECIN/VECOUT views of one UB range, 1 sync total |
| Generic 2-slot | 0 | `ConcatD<2>` : MICRO / MICRO_MERGED / ROWS / ROWS_MERGED / FLAT | everything else | TQueBind with 2 slots, per-segment `CopySegment` prefetch/drain |
| STREAM 4-slot | 2 | `ConcatD<4>` : STREAM_FLAT / STREAM_ROWS | streamTile ≥ 16 KiB **and** (FLAT: `blockUnits ≥ 8·(streamTile/32)`; ROWS: same batch count **and** ≥8 batches) | 4 slots in flight, best overlap — but the gate is the strictest in the package |

The sample case in the package (2 inputs, 3 + 5 fp32, axis 0, 32 B total) lands on TINY. Assume the judge's tiny family is broader than the sample — that assumption drives P0 below.

## 3. Directions, in priority order

### P0-1. Extend TINY from 2 inputs to 3–4 inputs
- **Where:** gate in `concat_d_plan.h` (`shapes.size() == 2 && nonempty == 2`); kernel `CopyTinyTwoSpans` in `concat_d.cpp`.
- **Change:** add a TINY_N variant that takes widths from `cachedWidths[0..3]` (host already computes the first 4) instead of the packed `rowAlign` pair. Keep everything else identical: single UB staging buffer, loads at `Align32` offsets, one MTE2_MTE3 sync, one store when all prefix offsets are 32 B-aligned, otherwise one store per span.
- **Why it should win on 910B:** a 3–4-input tiny point today falls to STATIC/`CopyStaticTile`, which loads the full 112 B tiling struct, loops inputs with per-span stores and, in the non-merged case, re-walks fragments. TINY_N removes the struct load and the TPipe-free-but-generic dispatch. On a 32–512 B point the data movement is <0.1 µs; essentially all of the measured time is this fixed overhead, so removing it is the whole game.
- **Risk:** low. Watch the UB sizing: `ubBytes = Σ Align32(width_i)` must stay ≤ the current 4 KiB gate. Keep the `static_assert(sizeof(ConcatDTilingData)==112)` unchanged — TINY_N reuses existing fields, no ABI change.
- **Verify:** host UT first; then on device confirm the point's tiling key is TINY (add a temporary host log of `mode` during testing), ≥20 runs, median.

### P0-2. Raise the tiny/static size gate from 4 KiB to 8 KiB
- **Where:** `concat_d_plan.h`, `plan.totalBytes <= 4096` static gate; TINY inherits it via STATIC_FLAT.
- **Why:** points at 4–8 KiB currently route to the generic 2-slot path with TQueBind setup and per-tile EnQue/DeQue — pure overhead at this size. 8 KiB of staging is trivial against the 910B UB reported by `PlatformAscendC::GetCoreMemSize(UB)` in CANN 9.1.0.
- **Risk:** low, but check both consumers of the gate: `CopySmall`'s single UB range and the bucket sub-mode's `bytes <= budget` test use their own budgets — raise only the routing gate, not the bucket budget.

### P1-1. Cache 8 input widths in tiling instead of 4
- **Where:** `ConcatDTilingData::cachedWidths[4]`; kernel `Width(i)` in `concat_d.h` falls back for i ≥ 4 to `ListTensorDesc::GetDesc` + a shape-array walk, and it is called inside the ROWS/FLAT loops.
- **Why it should win:** on 910B the scalar pipe is the narrowest pipe in this kernel — there is no vector work to hide it behind. For a 5–32-input point, every block pays descriptor reads proportional to input count. Host knows all widths at tiling time for free.
- **Cost / risk:** this **is** an ABI change: the struct grows (112 B → 144 B for 8 widths), the `static_assert` must be updated, and the kernel-UT tiling header (`tests/ut/op_kernel/concat_d_tiling.h`) must be updated in the same commit or the UT fails for a misleading reason. Also remember the CANN 9.1.0 judge staging lesson from your other packages: host sources are compiled standalone in staging — keep the change inside the existing headers, do not introduce a new cross-file include.
- **Verify:** rebuild + host UT + kernel UT; expect the win only on ≥5-input points — if the judge has none, skip this item.

### P1-2. Loosen the STREAM gate so the 4-slot path is actually reachable
- **Where:** tail of `BuildFromInferredShape` in `concat_d_plan.h`: STREAM_FLAT needs `blockUnits >= 8 * (streamTile/32)`; STREAM_ROWS needs identical batch counts under both tile sizes **and** `batches >= 8`.
- **Change (one at a time):** `batches >= 8` → `>= 4`; then, separately, FLAT multiplier 8 → 4.
- **Why:** 4 slots is the only configuration that keeps >2 DMAs in flight; with the current gate, most large points run 2-slot and leave MTE2/MTE3 idle gaps between tiles (`CopySegment` only prefetches one tile ahead).
- **Risk:** medium — smaller effective tile per slot can regress points with many small segments. A/B per point family, not globally.

### P2-1. Finer multi-core split for medium flat points
- **Where:** `useful = (totalBytes + 4095) / 4096` caps `blocks`.
- **Change:** 4096 → 1024 in the `useful` computation only.
- **Why:** an 8 KiB flat point is capped at 2 cores, 16 KiB at 4. `BlockRange` already splits on a 32 B unit, so a 1 KiB grain is safe. No effect on tiny points (1 core by design) or on ROWS points (split by rows).

### P2-2. Larger tile on the 2-slot generic path
- **Where:** `tileBytes = min(65536, ubBytes/4)` — the comment in the plan admits half the UB is left unused for the 2-buffer queue.
- **Change:** try `min(98304, ubBytes*3/8)` for the non-stream generic path only.
- **Why / honesty note:** fewer, longer DMAs on large points. Expected gain is small — large concat points on 910B are usually already close to HBM bandwidth. Do this last, and only keep it with a measured median gain.

## 4. What NOT to do

- Do not add a 16th mode. Mis-routing risk now exceeds any per-mode gain.
- Do not chase bank conflicts or vectorisation — there is no vector compute and no strided UB access in this kernel.
- Do not merge TINY into STATIC to "simplify": TINY's whole value is that it never loads the tiling struct (`GET_TILING_DATA_MEMBER` on one field, a CANN 9.1.0 feature this package already uses correctly).

## 5. A/B protocol (910B, CANN 9.1.0)

1. `source` the CANN 9.1.0 `set_env.sh`; `bash build.sh -j4`, then `-u` (host + kernel UT), then `-e` on device 0 — all must pass before timing.
2. For each judge point family (tiny / mid / large, by total bytes), record the **mode and tiling key actually selected** — a gate change no point routes through is not a result.
3. ≥20 runs per point, report medians. Keep a change only if its target family improves >3% and no other family regresses >3%.
4. With msprof on the 910B, check `aiv_scalar_ratio` on ≥5-input points before/after P1-1 (it should drop) and `aiv_mte2_ratio` / `aiv_mte3_ratio` overlap on large points before/after P1-2.
