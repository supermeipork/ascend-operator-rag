# ConcatD round 5 — P0 patch: TINY for 2–4 inputs + 8 KiB gate (910B / CANN 9.1.0)

**From:** `ConcatD_round5_tiny_dispatch_1236787.zip` (submission 1236787)
**Implements:** P0-1 and P0-2 from `01-ConcatD-optimisation-910B-CANN910.md` — the two
highest-priority items from the 2026-11-30 directions. One variable at a time still
applies on the device: this package changes only the TINY/static routing, nothing else.
**Package:** `ConcatD_round5_P0_TINY_N_8KiB_910B.zip` (same layout as the original: `code/…`)

## What changed (6 files)

| File | Change |
|---|---|
| `code/op_kernel/concat_d_tiling_data.h` | Added `CONCAT_D_TINY_SPANS = 15` (3–4-input TINY). Struct unchanged — still 112 B, `static_assert` untouched. |
| `code/op_host/concat_d_plan.h` **and** `code/op_host/concat_d_tiling.cpp` (embedded copy — both patched identically, verified byte-identical modulo whitespace) | **P0-1:** TINY promotion now accepts 2–4 inputs when every input is non-empty; mode 14 for 2 inputs, 15 for 3–4. **P0-2:** static gate `totalBytes <= 4096` → `<= 8192`, **plus** a force-single-core step (see §2). |
| `code/op_host/concat_d_tiling.cpp` (key mapping) | TINY key condition `mode == TINY_TWO_SPANS` → `mode >= TINY_TWO_SPANS`, so mode 15 also gets schMode 3. |
| `code/op_kernel/concat_d.cpp` | `CopyTinyTwoSpans` → `CopyTinySpans`: unpacks 2–4 widths, stages each span at an Align32 offset in one UB buffer, one `MTE2_MTE3` sync, one merged store when every non-last width is 32 B-aligned, else one store per span. Same intrinsics/patterns as the old function; the 2-input behaviour is identical. |
| `code/tests/ut/op_host/test_concat_d_tiling.cpp` | Fixed the stale placeholder: key `1UL` → `3UL`, data `"0 1 0 "` → the driver-verified string (see §3). |
| `code/tests/ut/op_kernel/test_concat_d.cpp` | Fixed the fixture: it assigned `totalNum` / `blockFactor` / `ubFactor`, fields that **do not exist** in `ConcatDTilingData`, so the UT could never compile. Now sets the real 14 fields, key `3`, runs `concat_d<3>` (TINY) instead of `concat_d<1>`. |

## 1. Packing format (the one design decision that differs from the directions doc)

The directions doc's P0-1 says the TINY_N variant should "take widths from
`cachedWidths[0..3]`". That cannot work as written: the TINY kernel entry reads
**only** `rowAlign` (`GET_TILING_DATA_MEMBER`), never the tiling struct — loading
the struct is exactly the cost TINY exists to avoid. So the widths are packed
into the one field TINY already reads:

- bits 0–13: width[0], bits 14–27: width[1], bits 28–41: width[2], bits 42–55: width[3]
- bits 56–58: span count (2–4)
- 14 bits is exact: TINY requires `totalBytes <= 8192`, so each width is ≤ 8192 = 1<<13.
  The host also has a `packable` guard (width ≥ 1<<14 → stays STATIC) in case the
  gate ever changes.

The old 2×32-bit packing (`w0 | (w1 << 32)`) is retired; host and kernel change
together in this package, so there is no mixed old/new combination to worry about.

## 2. Correction to the directions doc's P0-2 (found by the verification driver)

P0-2 as written — "raise only the routing gate" from 4 KiB to 8 KiB — **cannot
work on its own**. The `useful = (totalBytes + 4095) / 4096` heuristic splits a
4–8 KiB point across 2 cores first, and both the MICRO selection and the STATIC
block require `blocks == 1`, so the raised gate would never be reached. The
driver proved it: with the gate raised alone, an 8000 B point still routed
generic (key 0, 2 blocks).

The patch implements the *intent* instead: for flat points that the STATIC block
can take (≤4 inputs, `outerCount == 1`, `totalBytes <= 8192`, fits the tile),
`blocks` is forced to 1 right after the `useful` computation. Larger points and
multi-row (ROWS) points keep their multi-core split untouched. STATIC modes are
single-core by design (`CopySmall` has no cross-block split for FLAT), so
forcing one core is coherent, not a hack.

## 3. Verification done in this VM (no CANN / 910B here)

- **Host routing driver** (`driver.cpp`, included in this folder): compiles the
  patched `concat_d_plan.h` standalone with g++ and runs 13 cases. **13/13 pass.**
  Before/after routing (same driver against the original plan):

  | Case | Before | After |
  |---|---|---|
  | sample 2-in (3+5 fp32, 32 B) | TINY, key 3 | TINY, key 3 (rowAlign format changed) |
  | 3-in (3,5,2 fp32) | STATIC, key 1 | **TINY (mode 15), key 3** |
  | 4-in (3,5,2,4 fp32) | STATIC, key 1 | **TINY (mode 15), key 3** |
  | 4-in with an empty input | STATIC, key 1 | STATIC, key 1 (unchanged — empty span keeps STATIC) |
  | 5 inputs | generic, key 0 | generic, key 0 (unchanged) |
  | 2-in, 8000 B (1400+600 fp32) | generic, key 0, 2 blocks | **TINY, key 3, 1 block** |
  | 2-in, 8192 B (boundary) | generic, key 0, 2 blocks | **TINY, key 3, 1 block** |
  | 2-in, 8400 B / 8208 B | generic, key 0 | generic, key 0 (unchanged — above the gate) |
  | single input | STATIC_FLAT_MERGED, key 1 | unchanged |

  The driver also round-trips the packing (decode `rowAlign` → widths + count)
  for every TINY case, and prints the sample's UT string:
  `32 1 4 32 0 2 64 1 14 144115188076183564 12 20 0 0 ` — that is the string now
  in the host UT.

- **Kernel staging simulation** (`sim_tiny.py`): mirrors `CopyTinySpans` exactly
  (Align32 offsets, merged vs per-span stores). **312 cases byte-exact** (12
  hand-picked width sets + 300 random 2–4-span cases, widths 1–4096 B, aligned
  and unaligned), including the merged-store boundary cases.

- **Not verified here (needs CANN 9.1.0 / 910B):** the AscendC kernel does not
  compile in this VM (no CANN headers, no `tikicpulib`), so `CopyTinySpans` is
  verified by the simulation + by mirroring only patterns already in the file
  (`Load`/`Store` helpers, `LocalTensor[i]`, `list.GetDataPtr(i)`,
  `uint32_t fragments[4]`-style local arrays). The kernel UT fixture is fixed
  but likewise unbuilt here. The tiling key `3` for TINY is **derived, not
  observed**: key == schMode, as the shipped kernel UT's `ICPU_SET_TILING_KEY(1)`
  for `concat_d<1>` shows. If `build.sh -u` prints a different key or tiling
  string, send that output back instead of editing code to match this file.

## 4. Run it on the 910B (CANN 9.1.0)

```bash
source <CANN 9.1.0>/set_env.sh
bash build.sh -j4 -u        # host UT + kernel UT must both pass first
bash build.sh -j4 -e        # example on device 0 (sample case: 2-in TINY)
```

Then A/B per the directions doc's protocol: ≥20 runs per point, medians, keep
only if the target family (3–4-input tiny points, 4–8 KiB flat points) improves
>3% with no other family regressing >3%. Confirm the point's tiling key is 3
during testing (temporary host log of `mode`). Send back per-point times plus
which key each point took — a gate change no point routes through is not a result.

## 5. What is deliberately NOT in this package

- P1/P2 items (8 cached widths, STREAM gate, finer split, larger tile) — separate
  changes, separate A/B runs.
- The original round-5 package is untouched in `~/workspace/concatd_p0/orig/` for
  diffing; this zip contains only the patched `code/`.
