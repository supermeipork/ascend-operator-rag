# QuantUpdateScatter — 910B run sheet (optimized package, 2026-11-18)

Package: `QuantUpdateScatter_optimized_20261118.zip` (md5 `29dd6aa6804938b899494b2256a98119`)
Only 2 files changed vs your upload: `op_host/quant_update_scatter_tiling.cpp`
and `op_kernel/quant_update_scatter_single_tile.h`.

## 1. Build + unit tests (UT)

```bash
source /path/to/cann/set_env.sh
bash build.sh -j4
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include \
  GTEST_SOURCE_DIR=/path/to/googletest \
  bash build.sh -j4 -u
```

What to watch for:
- Host UT: the sample case [1, 2, 32] should now produce the tiling the UT
  expects — `colsPerCore=32, colParts=1` (all 18 fields). The old code
  produced `0, 1` here, so a pass on this UT is the direct check that the
  single-tile fix landed.
- Kernel UT runs the CPU sample generate/verify round-trip
  (`samples/sample.py generate` then `verify`).

## 2. Device example (first test point, NPU)

```bash
DEVICE_ID=0 bash build.sh -j4 -e
```

This builds the RUN package, installs it under `build/packages/`, runs the
aclnn example on device 0, and verifies the output against `reference.py`.
If it fails, keep the full log — the failing stage (build / UT / -e verify)
tells which of the two changed files to look at first.

## 3. Submit, then send back

- CANNJudge submission result / per-point times (µs) for the optimized package.
- The QuantUpdateScatter leaderboard screenshot, if you have it — its real
  TBest is still unknown here. The 4.13 / 4.06 / 4.42 / 4.41 / 4.83 µs
  figures from your earlier screenshot belong to MultilabelMarginLoss, not
  to this operator, so they are not the target for this file.
- Any UT or `-e` failure output, pasted as text.

With those times I can say exactly how much gap is left and where the next
change should go. No device timing was possible here (no NPU in this VM);
the CPU checks done here were: 167 single-tile shape configs pass
coverage/count/tile checks, and 60/60 random cases match `reference.py`.
