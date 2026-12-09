# ConfusionTransposeD P0 patch — remove the scalar-transpose fallback for small tiles

**Base:** `ConfusionTransposeD_R6S_split_rows_910B.zip` (R6S split_rows, 910B / CANN 9.1.0)
**Patch:** `ConfusionTransposeD_R6S_P0_ScalarFree_910B.zip` (same `code/` layout as the original)
**Reproduce it:** `python3 apply_patch_p02.py <original-zip> <out-dir>` — verified: re-running
the script from the original reproduces the shipped zip exactly (`diff -r` clean).
**Check the reach:** `g++ -std=c++17 -O2 -I<orig-tree>/code/op_host scalar.cpp -o scalar && ./scalar`
— no CANN/NPU needed.

## What it does (one variable only, for one clean A/B)

In `code/op_kernel/confusion_transpose_d.h`, `RunTask`'s condition

```cpp
if ((sizeof(T) == 8 && !t_->gather64) || task.rows * task.cols <= 16) {
    ScalarTranspose(output, input, task.rows, task.cols);
}
```

becomes

```cpp
if (sizeof(T) == 8 && !t_->gather64) {
    ScalarTranspose(output, input, task.rows, task.cols);
}
```

Tiles of ≤16 elements in ≤4-byte types now take the vector path (`ReorderTile` →
`VectorTranspose`, `TransDataTo5HD`) instead of `ScalarTranspose` — a scalar
`GetValue`/`SetValue` double loop bracketed by an `MTE2_S` / `S_MTE3` sync pair,
which serialises the core while nothing overlaps it. 8-byte types without gather
keep the scalar path: it is their only path. 8-byte types *with* gather already took
`GatherTranspose` for larger tiles.

## Why the vector path is safe for a 1×1 … 4×4 tile

- `VectorTranspose` already handles partial tiles by aliasing a valid row for unused
  lanes (its own comment), and the store clips to `rows × cols`. The buffered paths
  (`RunBuffered`, `RunFourSlotTranspose`) already call `ReorderTile` unconditionally,
  so 1-row edge tiles (rows = 1, cols up to 32) already go through this code — the
  patch only extends it to tiles where *both* dims are small.
- The same aliasing mechanism is what `CopyMatrix`'s `PermuteMatrix` uses for
  arbitrary small matrices.
- `RunTask` is the only caller of `ScalarTranspose`, and only on the single-slot path;
  the sync structure is unchanged (vector branch: `MTE2_V` → reorder → `V_MTE3`,
  same as the buffered paths).
- Both UTs use the FAST copy sample (`[2,3,4,5]` fp32), not a transpose, so **no UT
  change is needed** and neither UT's expectations move.

## Reach, measured host-side (`scalar.cpp`)

Sweep of 3,708 transpose shapes (rank 2–3, bytes 1/2/4/8, cores 8/20/40):

- **1,080 shapes have a tile with rows·cols ≤ 16** — in this sweep every one of them
  is a single small tile on a single-slot core (few tasks ⇒ single slot), at *every*
  core count (360 at cores 8, 360 at 20, 360 at 40). This is the family where the
  scalar loop plus two full-pipe syncs is the whole kernel: e.g. `[2,2]` int8 (1 task,
  4 elements), `[8,5,3]` fp32 (8 tasks, 15-element tiles).
- Of those, **270 shapes at cores = 20 move to the vector path** (90 each at 1, 2 and
  4 bytes). The 90 at 8 bytes keep the scalar path: `gather64` is only set when a
  tile has rows·cols ≥ 128, so it is never set for these tiny tiles — as specified,
  P0-2 changes nothing for 8-byte types here. (Larger shapes with a small *edge*
  tile and `gather64 = 1` would move that edge tile to Gather; none were in this grid.)

## What is NOT verified, plainly

- The AscendC kernel does not compile in this VM (no CANN headers), so the kernel is
  **not** rebuilt here; only the host-side reach is computed, and the tiny-tile vector
  path is reasoned from existing code (aliasing + store clipping), not device-measured.
- No device timing exists. The gain is confined to tiny transpose points — single
  small tile, ≤4-byte types. If no judge point has swapped dims with product ≤ 16,
  this patch changes nothing measurable; check the point shapes before spending a
  910B run on it.

## On the 910B (CANN 9.1.0)

`bash build.sh -j4 -u` (both UTs must pass unchanged), then `-e`, then A/B with ≥20 runs
and medians. Keep it only if the tiny-transpose family gains more than 3% with no
regression elsewhere — and send back the per-point times plus which tiling key each
point took and which points have ≤16-element tiles.

## Related: P0-1 (FAST UB 5,120 B → 16 KiB) — do not run on the 910B

See `PATCH-NOTES-P0-1.md` in this folder: driving the real host routing over 12,366
shapes shows the UB raise moves **zero** shapes to FAST and **nothing at all** at
20/40 cores (all 136 moved shapes are GENERAL → BUCKET at 8 cores only). That zip is
kept only in case a run ever exposes 8 AIV cores. Test P0-2 first.
