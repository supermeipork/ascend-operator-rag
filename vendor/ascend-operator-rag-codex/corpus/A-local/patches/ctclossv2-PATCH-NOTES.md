# CtcLossV2 P0 patch — resident gate 31 → 32 (NOT 47)

**Base:** `CtcLossV2_tuned_round6.zip` (round 6, 910B / CANN 9.1.0)
**Patch:** `CtcLossV2_round6_P0_Resident_S32_910B.zip` (same `code/` layout as the original)
**Reproduce it:** `python3 apply_patch.py CtcLossV2_tuned_round6.zip <out_dir>` — verified byte-identical to the shipped zip (diff -ru clean).
**Check the routing maths:** `python3 driver.py` — 63 checks pass, no CANN/NPU needed.

## What it does (one variable only, for one clean A/B)

`MAX_RESIDENT_TARGET_DIM` **31 → 32** in `code/op_host/ctc_loss_v2_tiling.cpp`.
S=32 points (batch 1, T ≤ 256, log_probs ≤ 64 KiB, UB equation ≤ 90%) now take the
resident path (tiling key 0) instead of bucketed/general. Nothing else moves:
in the driver sweep (C = 5 / 29 / 128, T = 10 / 64 / 128 / 256) exactly 11 shapes
move, all S=32 (the 12th, C=128/T=256, is already over the 64 KiB log_probs cap
for every S). The existing S=8 host-UT case is unchanged; a new S=32 case is added:
`ctc_loss_v2_1`, expected tiling `"50 1 64 10 1 5 32 0 0 0 0 "`, key 0.

## Correction to the directions doc — 47 cannot work as written

The separate directions doc (03-CtcLossV2, P0-1) says raise the cap 31 → 47.
Implementing that found two hard 64-bit limits in the kernel that make 47 unsafe:

1. **`traceMask` is `uint64_t`** (`BuildOffsets<true>` in the resident path,
   `code/op_kernel/ctc_loss_v2.h`). Worst-case `traceSize = 2*S − 1`:
   S=32 → 63 (largest shift 63, safe); S=33 → 65, so a shift `1ULL << traceSize`
   with `traceSize ≥ 64` is undefined behaviour and the window-advance bits are lost.
   The resident loop also reads `(traceMask >> remain)` with `remain < traceSize`,
   so the same overflow bites there.
2. **`TryRunSingleState`'s `repeated` is `uint32_t`** with `repeated |= 1u << i`,
   `i` up to `S−1`: S=32 → i ≤ 31 (safe); S=33 → `1u << 32` is undefined behaviour.

Both bounds agree: **32 is the largest cap that is safe without reworking the
kernel** (widening `traceMask` to 128 bits / two words and `repeated` to 64 bits
is a separate, larger change — not attempted here). The two kernel comments that
said "31" are updated to 32 with the reason noted; no kernel logic changed.

## Second correction found while implementing — the UB equation undercounts at S=32

`CanKeepSequenceResident` computed `stateBytes` as a fixed
`64 * (OFFSET_BYTES_PER_STATE + CHUNK_BYTES_PER_ELEM) = 1792 B`, with the comment
that the offset table and state scratch each occupy one 64-element block.
That is only true while `CeilAlign(2*S+1, 64) = 64`, i.e. S ≤ 31. At S=32 the
offset tables are 128 elements, and `InitVectorScratch()` — called lazily from
`RunCachedSample()` — actually allocates 2304 B (t1/t2/t3/mx 1024 + shift 256 +
jump/label 2×128×4 = 1024). The patch fixes the host formula to
`maxStatesPad * OFFSET_BYTES_PER_STATE + VEC_ALIGN * CHUNK_BYTES_PER_ELEM`
(`maxStatesPad = CeilAlign(2*S+1, 64)`), which equals the kernel's real scratch
at S = 8, 31 and 32 (driver-verified). Without this fix the guard would undercount
by 512 B at S=32 — small against the 90% UB guard (~235,930 B), but the guard
would no longer be accurate at exactly the shapes the patch newly admits.

## What is NOT verified, plainly

- The AscendC kernel does not compile in this VM (no CANN headers), so the
  kernel is **not** rebuilt here; only the host-side routing logic is replicated
  and checked by `driver.py`, and the two kernel comments are text-only.
- No device timing exists. The gain is confined to S=32, batch-1 points that
  were previously bucketed/general — one S value, not the S=32..47 family the
  directions doc imagined. If no judge point has S=32, this patch changes nothing
  measurable; check which S values the judge points actually use before spending
  a 910B run on it.

## On the 910B (CANN 9.1.0)

`bash build.sh -j4 -u` (the new `ctc_loss_v2_1` case must pass alongside the
old one), then `-e`, then A/B with ≥20 runs and medians. Keep it only if the
S=32 family gains more than 3% with no regression elsewhere — and send back the
per-point times plus which path (resident / bucketed / general) each point took.
After the run, add one self-made largest-eligible S=32 shape to the `-e` run
(the UB equation is now exact for S=32, but a near-limit shape is the real test).

## Next P0 (not in this patch)

P0-2 from the directions doc — batch the per-sample length reads in the general
path (`ReadLength` in `ctc_loss_v2.h`, one DMA into the existing `lenBuf_`) —
is untouched here, one variable at a time.
