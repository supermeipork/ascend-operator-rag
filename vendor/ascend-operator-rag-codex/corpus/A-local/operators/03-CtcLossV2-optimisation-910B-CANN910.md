# CtcLossV2 — Optimisation Directions (separate edition)

**Package:** `CtcLossV2_tuned_round6.zip`
**Target environment (confirmed):** Ascend **910B** (`build.sh` default `COMPUTE_UNIT=ascend910b`), **CANN 9.1.0**, AIV-only, 2 template keys (schMode 0 = resident, 1 = general/bucketed).
**Status:** code-grounded directions only; nothing device-timed in this VM. A/B on the 910B under CANN 9.1.0 before keeping any item.

---

## 1. What decides time on 910B for this operator

CTC forward recurrence: for each sample, for each time step t, a state row of width U = 2·s + 1 is computed from the previous row (log-add of up to 3 predecessors + emission log-prob). The recurrence is **serial in t** — it cannot be split across cores within a sample. So on 910B the time of a point is decided by:

1. **Which of the three paths the host selects** (resident ≫ bucketed ≫ general in efficiency) — the gates are hard cliffs.
2. **Per-row fixed cost in the general path**: one log-probs row load (`LoadRow`, with its own sync pair), offset-table work per sample, and per-sample length reads — all scalar/sync overhead that repeats T times.
3. **Vector efficiency of `ComputeRow`**: the packed-predecessor Gather + triple-Exp log-add is already the tuned core (round 6); what remains is how often its fast conditions (`packed`, `packedStride <= THREE_EXP_MAX_STRIDE`) actually hold.
4. **Parallelism = batch only.** `blockDim = min(coreNum, batch)`. Any point with batch < core count leaves cores idle by construction.

Precision boundary (do not cross): the kernel is bit-aligned with the built-in TIK implementation — -inf windows, NaN propagation, `zero_infinity`, and the `CanAccumulateOnScalar` guard are all deliberate. No numeric shortcuts.

## 2. Path inventory as shipped (round 6)

| Path | Key | Gate (host `ctc_loss_v2_tiling.cpp`) | Behaviour |
|------|-----|----------------------------------------|-----------|
| Resident | 0 | `CanKeepSequenceResident`: batch=1, T ≤ 256, max target ≤ 31, log_probs ≤ 64 KiB, UB equation ≤ 90% UB | Whole log-probs + whole alpha table in UB; merged input loads; one multi-block write-out (`CopyCachedAlpha`); single-state sub-path (`TryRunSingleState`, ≤61 frames) |
| Bucketed | 1, blockFactor=0 | batch=1, T ≥ 16, staged chunk ≥ general chunk | 8-row buckets (`CTCLOSSV2_SEQUENCE_BUCKET_ROWS`), 2 lp slots + 2 alpha-out slots, next bucket prefetched while current recurs |
| General | 1, blockFactor ≥ 1 | fallback | Split by sample across cores; per sample: scalar length reads, offset build, per-row `LoadRow` + `ComputeRow` + `WriteRow` (each row written back to GM), zero-fill of the alpha tail |

Sample case (T=10, N=1, C=5, S=8, U=17) lands on **resident**. Judge points with larger T, S or batch fall off the cliff in that order — the directions below are ordered by cliff.

## 3. Directions, in priority order

### P0-1. Widen the resident gate — raise the target-length cap first (31 → 47), then T (256 → 384)
- **Where:** `MAX_RESIDENT_TARGET_DIM` / `MAX_RESIDENT_TIME_STEPS` in `ctc_loss_v2_tiling.cpp`; the guard is `CanKeepSequenceResident`'s UB equation (lp bytes + alpha bytes + target buffer + state scratch ≤ 90% of the UB reported by PlatformAscendC under CANN 9.1.0).
- **Why it should win:** resident is the only path with zero per-row GM traffic for alpha and a single write-out. A point at S=32 today drops to bucketed/general and pays per-row or per-bucket GM round-trips for all T rows. The caps are policy constants, not physical limits — the UB equation underneath is the real guard and it stays in place.
- **Order matters:** raise S first (alpha row width grows, lp size unchanged), measure; then T (both lp and alpha grow linearly). One constant at a time.
- **Risk:** medium — if the UB equation is optimistic anywhere, the failure mode is a UB overflow on device, not a slowdown. After each raise, run the largest resident-eligible shape you can construct through `-e` before trusting it.

### P0-2. Batch the length reads in the general path (one DMA for all lengths)
- **Where:** kernel `Process` + `ReadLength` in `ctc_loss_v2.h`: for batch > 1, each sample's `target_length` is fetched with its own `DataCopyPad` bracketed by `S_MTE2` / `MTE2_S` syncs; `ScanMaxTargetLen` already bulk-loads in 2048-word chunks, but the per-sample reads remain.
- **Change:** load `target_lengths` and `input_lengths` for the core's whole sample range once into `lenBuf_` (2048 words already allocated), then read values from UB inside the sample loop. Same treatment for the `input_lengths` read inside the per-sample setup.
- **Why it should win on 910B:** each scalar GM read + sync pair is a full pipeline drain on the scalar pipe. For a batch point with small T×U per sample, these serial reads — not the recurrence — are the largest single cost. This is the same serial-sync pattern you already removed in PadV3Grad's AddRun brackets.
- **Risk:** low. Lengths are read-only and the buffer exists; mind the int64-lengths case (2 words per length, flags `CTCLOSSV2_TARGET_LENGTH_INT64` / width-differs bit).

### P1-1. Bucket rows 8 → 16 in the bucketed path
- **Where:** `CTCLOSSV2_SEQUENCE_BUCKET_ROWS = 8` in `ctc_loss_v2_tiling_data.h`; host `CalcStagedChunkElems` derives `STAGED_ROWS = 2 * bucketRows` and will automatically stop selecting bucketed where the doubled staging no longer fits the UB equation.
- **Why:** every bucket boundary costs a prefetch wait + an output-slot wait (`MTE3_V`). For long-T single-sample points (the bucketed path's whole purpose), doubling the bucket halves the number of boundaries while the recurrence work per bucket doubles — pure overhead reduction.
- **Risk:** low–medium. The host-side selection already protects UB; the regression risk is only that some mid-T points stop qualifying as bucketed and fall to general — check path selection per point when A/B-testing, not just total time.

### P1-2. Audit and widen the triple-Exp packed condition
- **Where:** kernel `ComputeRow`: `tripleExp = packed && packedStride <= THREE_EXP_MAX_STRIDE` with `THREE_EXP_MAX_STRIDE = (64/3)/8*8 = 16`, and `packed` requires U ≤ `PACKED_PREDECESSOR_MAX_STATES = 32`.
- **Change:** first instrument (host log or a counter build) which (U, packedStride) combos the judge-relevant shapes actually produce; if a common family sits at stride 24, extend the bound by one PREFIX block (8) and confirm the scratch aliasing (`packedScratch` vs `shiftScratch` vs `jumpScratch` in `ComputeRow`) still has disjoint storage at the wider stride.
- **Why:** falling out of triple-Exp means 3 separate `Exp` calls + extra Gathers per chunk instead of one masked Exp over the packed layout — a per-row, per-chunk cost multiplied by T.
- **Risk:** medium — the aliasing in `ComputeRow` is delicate (comments in the code say so). Do not widen blind; verify precision output equality on the kernel UT after the change.

### P1-3. Use idle cores for the alpha zero-fill and tail work (small-batch points)
- **Where:** kernel `Process` splits only by sample; `ZeroRange` / tail zeroing is done by the owning core; host sets `blockDim = min(coreNum, batch)`.
- **Change:** when batch < coreNum, let otherwise-idle cores take contiguous chunks of the log_alpha zero-fill (it is embarrassingly parallel and independent of the recurrence), coordinated by GM offsets only — no cross-core sync needed if ranges are disjoint and the owning core's writes never overlap the filled range.
- **Why:** for N=1–4 points on a 910B, most AIV cores are idle for the entire kernel; the zero-fill is real GM traffic currently serialised on 1–4 cores.
- **Explicit non-goal:** do not try to split the t-recurrence itself across cores. It is sequential; every "parallel CTC forward" scheme changes either numerics or the -inf window semantics.

### P2-1. Per-row GM write-back in the general path → double-buffered row staging
- **Where:** general path `Forward`/`WriteRow`: each computed row is stored to GM immediately (`V_MTE3` sync + DataCopyPad per row).
- **Change:** stage 2 rows in UB and store row t−1 while computing row t (the bucketed path already proves this pattern with its 2 output slots; this is back-porting it).
- **Why / honesty note:** helps only general-path points with large T and batch > 1 — the narrowest family of the three paths. Do it only if per-point results show such points matter.

### P2-2. Skip `ScanMaxTargetLen` when batch is small
- **Where:** `Process`: batch > 1 always runs the full scan to get sMax (which sets U for the whole kernel launch).
- **Note:** U must be uniform across samples in one launch (it defines the alpha row stride), so the scan is semantically required — but for batch ≤ 2048 words it is already a single DMA; the saving would be tiny. Listed so it is not re-proposed: **skip this item** unless profiling shows the scan on the critical path.

## 4. What NOT to do

- Do not touch the log-add numerics, the Exp-based evaluation, or `CanAccumulateOnScalar` — precision failures cost more than any time saved.
- Do not try to drop or compress the `log_alpha` write-out: it is a declared output and the sample case checks it element-wise (rtol/atol 1e-4).
- Do not raise `MAX_CHUNK` (4096) in the general path without re-checking `CHUNK_BYTES_PER_ELEM` accounting — chunk buffers are 5 tensors deep (t1/t2/t3/mx + offsets) and the UB equation in `CalcChunkElems` is the only thing keeping them inside UB.

## 5. A/B protocol (910B, CANN 9.1.0)

1. Build: `bash build.sh -j4` (default soc ascend910b), `-u`, then `-e` on device 0. All green before timing. After any resident-gate change, add one self-made largest-eligible shape to the `-e` run.
2. For every point, record **which path it took** (resident / bucketed / general — log `blockFactor` and the tiling key host-side during testing). Gate changes are only real if points actually move paths.
3. ≥20 runs, medians; keep a change only if its target family improves >3% and nothing else regresses >3%.
4. msprof checks: scalar-pipe ratio for P0-2 (should drop on batch points), MTE2/MTE3 ratios for P1-1, vector-pipe ratio for P1-2.
