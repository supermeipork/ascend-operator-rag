# Optimisation directions — ConcatD R5 / ConfusionTransposeD R6S / CtcLossV2 R6

Checked 2026-11-30 from the three packages as uploaded. No CANN / 910B in this VM:
nothing below is device-verified. Every item is code-grounded (file + mechanism),
and must be A/B-tested on the 910B, ≥20 runs, medians, ±3% decision band, before it is kept.

Common diagnosis for all three: they are already heavily specialised (15 ConcatD modes,
20 ConfusionTransposeD keys, 3 CtcLossV2 paths). The remaining cost on test points is
mostly **fixed overhead and gate misses** — a point that misses its fast gate falls into a
general path that is 3–10× slower per byte — not raw DMA bandwidth. So the highest-value
work is widening gates and deleting per-task scalar work, not adding new modes.

---

## 1. ConcatD — round5_tiny_dispatch (sample point: 2 inputs, 3+5 fp32 = 32 B, axis 0)

Already done well: TINY key reads only `rowAlign` (widths packed in one uint64),
no TPipe, no tiling-struct load, 2 loads → 1 MTE2_MTE3 sync → 1 store when merged.

| # | Direction | Where | Why / expected gain |
|---|-----------|-------|---------------------|
| C1 | **Extend TINY from 2 inputs to ≤4 inputs** | `concat_d_plan.h` TINY gate (`shapes.size()==2`); `CopyTinyTwoSpans` in `concat_d.cpp` | Today any tiny point with 3–4 inputs misses TINY and pays the full STATIC/`CopySmall` path (full tiling struct, per-input loop, fragment stores). Pack widths 3–4 into `cachedWidths[0..3]` and keep the same no-TPipe, single-sync staging. This is the single most likely point-level win if the judge's tiny points use >2 inputs. |
| C2 | **Raise the TINY size gate 4 KiB → 8 KiB** | plan: `totalBytes <= 4096` static gate | UB staging cost is `Align32(w0)+Align32(w1)`; 8 KiB still fits trivially. Points at 4–8 KiB currently go STATIC. Verify UB budget in `CopyTinyTwoSpans` before raising. |
| C3 | **Cache all widths on host, not 4** | `ConcatDTilingData::cachedWidths[4]`; kernel `Width(i)` falls back to `ListTensorDesc::GetDesc` + shape walk for i ≥ 4, inside the row loop | For 5–32 inputs on ROWS/FLAT, every block re-reads descriptors on the scalar pipe. Extend the cache to 8 (ABI: struct is `static_assert`ed at 112 B — bump deliberately and update UT tiling headers together). Removes scalar work proportional to inputs × blocks. |
| C4 | **Loosen the STREAM gate** | plan tail: STREAM_ROWS requires `sameBatchCount && batches >= 8`, STREAM_FLAT requires `blockUnits >= 8 * (streamTile/32)` | The 4-slot streaming path (`ConcatD<4>`) is the only one that overlaps >2 tiles, but the gate is so strict most large points stay on 2 slots. Try `batches >= 4`; A/B per point family — revert if a family regresses (more slots = smaller tile). |
| C5 | **Finer core split for medium sizes** | plan: `useful = (totalBytes + 4095) / 4096` caps block count | An 8 KiB flat point gets at most 2 cores, 16 KiB at most 4. For a pure copy, 1 KiB granularity is safe (32 B unit already enforced by `BlockRange`). Lowers the longest-core time on mid-size points; no effect on tiny points (they are 1-core by design). |
| C6 | **Use more UB on the 2-slot path** | plan: `tileBytes = min(65536, ubBytes/4)` — comment admits half the UB is left idle | With 2 slots, `tileBytes = ubBytes/2 − reserve` is available. Fewer, larger DMAs on large points. Lowest priority: large points are usually already bandwidth-bound. |

Do NOT: add more static sub-modes. There are already 6 STATIC variants; each new one
raises the chance a judge point is mis-routed.

## 2. ConfusionTransposeD — R6S split_rows (sample point: [2,3,4,5] fp32, perm [0,2,1,3])

Already done well: FAST (≤32 KiB, no TPipe, 1 task/core), MATRIX / MATRIX_BATCH
(host-precomputed task table), BUCKET, DENSE (single Gather for a whole 64-bit plane),
general path with 4-slot manual event pipeline for transpose.

| # | Direction | Where | Why / expected gain |
|---|-----------|-------|---------------------|
| T1 | **Raise FAST limits** | `confusion_transpose_d_tiling_data.h`: `CTD_FAST_UB_BYTES = 5120`, `CTD_FAST_MAX_BYTES = 32768` | FAST is the cheapest path (one DataCopyPad + one sync + one store per core) but its UB budget is only 5 KiB. Raising to 16–32 KiB pulls mid-size copy (non-transpose) points off the general TPipe path. Check `CopySmall`'s single UB region sizing when raising. |
| T2 | **Precompute general-transpose task addresses on host** | kernel `DescribeTranspose` + `SourceRowOffset`: per-task scalar loop over rank with `%` and `/` per axis | MATRIX_BATCH already proves the pattern (one 64-bit load per tile). Extend a packed task table to the general transpose path when `taskNum <= 192`: kernel then does zero division per task. Scalar division is the hidden cost when there are many small 32×32 tiles. |
| T3 | **Kill the scalar-transpose fallback for small tiles** | kernel `RunTask`: `rows*cols <= 16` (or int64 without gather) → `ScalarTranspose`, a `GetValue/SetValue` double loop bracketed by MTE2_S / S_MTE3 syncs | Per-element scalar transpose is the slowest code in the package. For ≤16-element tiles, a single strided DataCopyPad pair (load rows, store columns with gap) is almost always faster than 16 scalar round-trips + 2 full syncs. A/B this threshold specifically: 16 → 0 (never scalar for ≤4-byte types). |
| T4 | **Widen MATRIX_BATCH gates** | plan `MakeMatrixBatchPlan`: requires `taskNum <= usedCores*4` and `<= 192`, `elementBytes <= 4` | Batch is the best transpose path (2 slots, host-packed tasks, `PermuteMatrix` via TransDataTo5HD). Points with 5–8 tiles/core fall back to the general 32×32 path. Try `usedCores*8` / 384 tasks (tiling struct grows — check raw tiling capacity in the judge staging). |
| T5 | **Bigger transpose tile when one axis is long** | general plan: `ubFactor = EDGE*EDGE`, EDGE = 32 fixed; in+out buffers = 2 × 32×32 × dtype | A 32×32 tile under-uses UB (≈8 KiB of ≈192 KiB for fp32 in+out at 4 slots). When the contiguous axis ≥ 128 and the last axis ≤ 32, a 32×128 rectangular tile cuts task count 4× and improves DMA burst length on both load and store. This is the one structural change worth prototyping — behind a new key, A/B only on long-axis points. |
| T6 | **Dense (int64) plane size** | `CTD_DENSE_MAX_WORDS = 128` (64 elements per core-plane); offsets table is built scalar, element by element, in `CopyDense` | The single-Gather dense path is elegant but capped at 64 elements/plane. Raising to 512 words mainly helps if judge int64 points are larger; the scalar offset fill then becomes the cost — precompute offsets on host into tiling (host already builds `plan->offsets`). Medium priority, only if int64 points exist beyond tiny sizes. |

Do NOT: raise `slots` beyond 4 in the general path — event-ID pressure and the
`i & (depth-1)` wrap already assume power-of-two depths ≤ 4.

## 3. CtcLossV2 — tuned round6 (sample point: T=10, N=1, C=5, S=8 → U=17)

Already done well: resident path (whole sequence in UB, one multi-block write-out),
bucketed path (2 in / 2 out slots, 8-row buckets, prefetch next bucket), packed
predecessor Gather + triple-Exp path, single-state fast path, scalar-accumulation
guard. Host chooses resident → bucketed → per-sample parallel, in that order.

| # | Direction | Where | Why / expected gain |
|---|-----------|-------|---------------------|
| L1 | **Widen the resident gate** | host `CanKeepSequenceResident`: `T <= 256`, `S <= 31`, `log_probs <= 64 KiB`, batch == 1 | Resident is by far the cheapest path (no per-row GM traffic for alpha). Each bound is a hard cliff: a point at S=32 or T=300 drops to bucketed/general. The real constraint is the UB equation in the same function — raise the caps one at a time (S first: 31 → 47) and let the UB check remain the guard. Highest value if judge points sit just past a cliff. |
| L2 | **Bucket rows 8 → 16** | `CTCLOSSV2_SEQUENCE_BUCKET_ROWS = 8` (tiling data header); host `CalcStagedChunkElems` uses `STAGED_ROWS = 2 * bucketRows` | Halves the number of bucket boundaries (each boundary = prefetch wait + output-slot wait) for long-T single-sample points. Cost: staged lp+alpha bytes double — the host UB equation already accounts for it; it will simply stop selecting bucketed where it no longer fits. |
| L3 | **Remove the per-length scalar GM reads in the general path** | kernel `Process`/`ReadLength`: one `DataCopyPad` + 2 syncs **per sample** for `target_lengths`, plus `ScanMaxTargetLen` pass | For batch > 1 with small T×U per sample, these serial scalar reads dominate. Load all lengths once into `lenBuf_` (already 2048 words) in one DMA, then read values from UB inside the sample loop. Same for `input_lengths` inside `Forward`. |
| L4 | **Parallelise beyond batch** | host: `blockDim = min(coreNum, batch)`; kernel splits only by sample | When batch < coreNum (e.g. N=2 on 40+ cores), most cores idle while one sample's T×U recurrence runs serially. There is no easy split of the time recurrence, but the **zero-fill of log_alpha and the final loss reduction** can be split across idle cores. Modest, safe win for small-batch points; do not attempt to split the recurrence itself. |
| L5 | **Extend the single-state / packed paths** | `PACKED_PREDECESSOR_MAX_STATES = 32`, `THREE_EXP_MAX_STRIDE = 16`, `SINGLE_STATE_MAX_FRAMES = 61` | These micro-paths are where the round-6 tuning already won. Audit which judge-relevant (U, stride) combos just miss `packedStride <= THREE_EXP_MAX_STRIDE`; widening the triple-Exp stride bound by one PREFIX block (8) is a small, contained experiment. |
| L6 | **Skip the alpha write-out where the judge only checks loss — NO** | — | Listed to close it off: `log_alpha` is a declared output, the sample case checks it element-wise. Do not optimise it away. |

Do NOT: change the log-add numerics (Exp-based logadd, -inf handling, NaN propagation).
The header documents bit-alignment with the built-in TIK implementation; any numeric
shortcut risks precision failures that cost far more than time.

---

## Suggested order of work (one variable at a time, A/B each)

1. **C1 + C2** (ConcatD TINY widening) — smallest change, directly targets tiny points.
2. **L1** (CtcLossV2 resident S cap) — one constant + UB guard already present.
3. **T1** (ConfusionTransposeD FAST UB) — one constant + one buffer size check.
4. **L3** (CtcLossV2 batched length load) — removes a per-sample serial sync chain.
5. **T3** (scalar-transpose threshold) — contained, measurable on small-tile points.
6. **C4 / T4 / L2** (gate loosening) — only after 1–5, one gate at a time.
7. **T5** (rectangular transpose tile) — the only structural prototype; last.

For every step: record per-point times before/after (≥20 runs, median), keep the change
only if the median improves >3% on its target family with no regression >3% elsewhere,
and note the tiling-key / mode each point actually took (add a host-side log line during
testing if needed) — a gate change that no point actually routes through is not a result.
