# QuantUpdateScatter R2 — reciprocal_scale fix

## What was wrong
In the R2 package (submission 1185619, 2026-11-14), host tiling hardcodes
`tiling->reciprocalScale = 0` and never reads the `reciprocal_scale` attribute,
even though the def declares it, the reference implements it, and both kernel
paths branch on it (`quant_update_scatter.h:86,345` and
`quant_update_scatter_single_tile.h:142`). A graph-mode caller setting
`reciprocal_scale=true` would silently get Div results instead of Mul results.
This is the same defect flagged in Chapter 8 of the R2 deep explanation, and
the same one already fixed in the 2026-11-18 optimized package.

## The fix (one file only)
`quant_update_scatter_tiling.cpp` — replace the hardcoded line with the
attr read, copied from the 2026-11-18 fix:
- `context->GetAttrs()`, `GetAttrPointer<bool>(3)` — index 3 is correct:
  def declares attrs in order reduce(0), axis(1), quant_axis(2),
  reciprocal_scale(3), and the host UT pushes them in the same order.
- Null-safe: a null attrs pointer or null attr pointer leaves the value 0.
- See `reciprocal_scale_fix.patch` for the exact diff (13 added lines, 1 removed).

## Verification done here (no CANN in this VM — not compiled or device-timed)
- Diff against the original R2 file shows only this one hunk; nothing else changed.
- The fixed code is line-for-line the same attr-read pattern as the 2026-11-18
  optimized package's `quant_update_scatter_tiling.cpp` (lines ~257-267 there).
- With the sample/UT attr value (`reciprocal_scale=false`), the patch writes 0,
  exactly as before — so the host UT expected tiling string
  `32 2 1 1 1 1 1 1 32 32 1 0 0 32 1 0 2 1` is unchanged (reciprocalScale is the
  12th field, currently 0). With `true` it writes 1 and the kernel takes the
  Mul branch. No other tiling field is touched.
- Kernel side needs no change: both paths already read `tiling->reciprocalScale`.

## How to use it
Copy `quant_update_scatter_tiling.cpp` over
`code/op_host/quant_update_scatter_tiling.cpp` in the R2 package, rebuild,
and re-run the host UT — it should still pass with the same expected string.
To prove the fix, flip the UT's 4th attr to `true` and confirm the 12th
tiling field becomes 1 (a one-line UT change, not included here, so the
shipped UT stays green as-is).
