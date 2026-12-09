# PReluGradUpdate (Problem 7) — 910B run sheet (CANN 9.1.0)

Package: `PReluGradUpdate_V1.6_prefetch4_startup_AB_910B.zip`
Development baseline: **CANN 9.1.0, Ascend 910B (910B3)** — confirmed by you on
2026-11-23. The package README allows 9.0.0 or 9.1.0, but run everything
below under 9.1.0 so the result matches the explanation document
(`prelu-grad-update-deep-explanation.md`, Chapters 0–6).

## 0. Environment first

```bash
source /path/to/cann/set_env.sh   # your CANN 9.1.0 set_env.sh
```

Install the Python reference deps first (per the package README):
`numpy`, `ml_dtypes` — plus `torch`/`tensorflow` if `samples/reference.py`
imports them on your machine.

## 1. Build (RUN package)

```bash
bash build.sh -j4
```

Default compute unit is `ascend910b` (hard-coded in `build.sh`). Success =
a kernel `.o` under `build/op_kernel/ascendc_kernels/binary/ascend910b/` and
a non-empty `build/custom_opp_*.run` package. If the build fails here, keep
the full log — nothing later in this sheet can run without it.

## 2. Unit tests (CPU)

```bash
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include \
  GTEST_SOURCE_DIR=/path/to/googletest \
  bash build.sh -j4 -u
```

GoogleTest is used from local source (1.14.0 suggested); nlohmann/json
3.11.3 headers are not auto-downloaded. What to watch for:

- **Host UT — the direct check:** the sample case [4, 6, 8] fp32 must produce
  the packed tiling words **`1688884220002496 / 206158430256`**, tilingKey `4`
  (`SMALL_FP32`), on 4 cores. Those are the exact values the explanation's
  Python port of `CalcTilingFromDims` + `MakeSmallTiling` reproduced
  (experiment E-4), so a pass here confirms the tiling arithmetic on device
  matches the document.
- The kernel UT runs the CPU `samples/sample.py generate` → `verify`
  round-trip. Note the README's default: `-u` **skips the inner-kernel
  numeric assertions**; only enable them with
  `ENABLE_INNER_KERNEL_UT=ON bash build.sh -u` after preparing the inner
  fixture — do not treat a default `-u` pass as a numeric kernel proof.

## 3. Device example (first NPU test point only)

```bash
DEVICE_ID=0 bash build.sh -j4 -e
```

This rebuilds the RUN package, runs the aclnn example on device 0, and
verifies against `reference.py`. The first (only) sample in `samples/` is
grads/features fp32 [4, 6, 8] (192 elements), weights fp32 [6], tolerance
rtol/atol `1e-4`. Expected success output (experiment E-5, CPU cross-check):

```
PASS: dx.bin, mismatched=0/192
PASS: update.bin, mismatched=0/192
PASSED
```

## 4. If something fails

- **Build fails:** paste the failing stage + the CANN version line from
  `set_env.sh` — 9.1.0 API compatibility could not be compile-checked here
  (no CANN toolchain in this VM).
- **Host UT tiling mismatch:** compare the actual packed words against
  `1688884220002496 / 206158430256` — the difference locates the tiling
  field that moved.
- **Device `-e` verify fails:** keep the `samples/build/` outputs; note
  whether dx or update mismatched, and by how much vs the 1e-4 tolerance.
  Remember the kernel computes in fp32 on purpose — direct bf16 arithmetic
  gives ~1.04% max relative error (experiment E-3), so a bf16-precision
  complaint is expected behaviour, not a bug.
- Two small code/comment mismatches already flagged in the explanation
  (Chapter 6) are harmless as written and need no fix before running:
  the tiling-key comment says 2 bits where the code correctly uses 3, and
  `prefetchOutQ` is declared with 1 slot but allocated 2.

## 5. Send back

- Build / UT / `-e` result (pass, or the failing log as text).
- If you submit it to CANNJudge: the submission result and per-point
  times (µs), so the gap to TBest can be measured — no leaderboard TBest
  for problem 7 has been provided yet.

No device timing was possible here (no NPU in this VM). The CPU checks done
for the explanation were: tiling port reproduces the host UT words exactly;
a 9-shape mode table ([2048,64,8] → mode 4 prefetch, tileLen 2560;
[1,65,1] → mode 0, refused small mode because C=65 exceeds the 64-channel
cap); `sample.py` generate/verify PASS 192/192.
