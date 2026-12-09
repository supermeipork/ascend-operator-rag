# StridedSliceGrad fourbuf (Problem 9) — 910B run sheet (CANN 9.1.0)

Package: `StridedSliceGrad_1319203_fourbuf_AB_20261115.zip` (submission 1319203)
Development baseline: **CANN 9.1.0, Ascend 910B (910B3)**. The package README
allows 9.0.0 or 9.1.0, but run everything below under 9.1.0 so the result
matches the explanation document
(`strided-slice-grad-deep-explanation.md`, Chapters 0–6).

This is the **current** StridedSliceGrad code — it supersedes the v7/v9 line.
Do not mix its results with the v9 CANNJudge screenshot (old line, still
pending): fourbuf times belong in a new tracker row of their own.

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

## 2. Fix the stale host-UT expectation FIRST — otherwise `-u` will fail

The host UT's expected tiling-data string is still the template placeholder
`"0 1 0 "` (file `tests/ut/op_host/test_strided_slice_grad_tiling.cpp`,
line 48; its own TODO admits the values were never updated after the tiling
logic changed). The tiling key `1` in the same line is correct. As shipped,
`-u` will fail on this one comparison — that is a stale expectation, not a
tiling bug.

Before running `-u`, replace the `"0 1 0 "` in that line with the string
below (one line, trailing space included):

```
240 120 120 180 17179869188 4294967300 0 0 0 0 0 0 0 2 4 5 6 0 0 0 0 2 3 5 6 0 0 0 0 
```

What it is, field by field (struct order in
`op_kernel/strided_slice_grad_tiling_data.h`): totalNum 240, blockFactor 120,
ubFactor 120, dyNum 180; then the four int32 fields packed two-per-int64
(rank 4 + dyRank 4 → 17179869188; vectorLen 4 + unit 1 → 4294967300);
indexIs64 `0 0 0` (+ padding); masks `0 0 0 0 0`; dims `2 4 5 6 0 0 0 0`;
dyDims `2 3 5 6 0 0 0 0`. The 240/120/120 numbers are the explanation's
experiment E-3 (sample y [2,4,5,6] fp32, 64 cores: grain 120 after the
whole-row adjustment, 2 blocks); the packed string itself was verified in
this VM by compiling the package's own header and serialising it exactly
the way the UT executor does (`to_string<int64_t>` over the raw bytes,
232 bytes = 29 int64 values). It has **not** been observed from a real UT
run — no CANN here — so if `-u` prints a different string, send that
string back instead of editing the code to match this one.

## 3. Unit tests (CPU)

```bash
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include \
  GTEST_SOURCE_DIR=/path/to/googletest \
  bash build.sh -j4 -u
```

GoogleTest is used from local source (1.14.0 suggested); nlohmann/json
3.11.3 headers are not auto-downloaded. What to watch for:

- **Host UT — the direct check:** the sample case y [2,4,5,6] fp32, dy
  [2,3,5,6], all masks 0, must produce tilingKey `1`, blockDim `2`,
  workspace `{0}`, and the tiling-data string in §2. A pass here confirms
  the tiling arithmetic on device matches the document.
- **Kernel UT — read the result with care:** `tests/ut/run.sh` runs the
  host UT, then `sample.py generate`, then the kernel UT, then
  `sample.py verify` on the kernel UT's output. The kernel UT's fixture
  only sets three tiling fields (totalNum = blockFactor = ubFactor = 4)
  and leaves the rest zero — its TODO also admits a template origin — and
  the README says the default `-u` skips the inner-kernel numeric
  assertions (only enable them with `ENABLE_INNER_KERNEL_UT=ON` after
  preparing the inner fixture). So a default `-u` pass is a build +
  host-tiling check, not a numeric kernel proof; a kernel-UT verify
  failure is ambiguous on its own — report it, do not conclude the
  device kernel is wrong. The device check is §4.
- The op_api UT needs a device context and is skipped by default; run it
  only after the RUN package is built, with
  `RUN_OP_API_UT=1 DEVICE_ID=0 bash build.sh -u`.

## 4. Device example (first NPU test point only)

```bash
DEVICE_ID=0 bash build.sh -j4 -e
```

This rebuilds the RUN package, runs the aclnn example on device 0, and
verifies against `reference.py`. The first (only) sample in `samples/` is
y [2,4,5,6] fp32 (240 elements), dy [2,3,5,6] fp32 (180 elements),
begin [0,1,0,0], strides all 1, no masks, tolerance rtol/atol `1e-4`.
Its scatter structure is 2 runs of length 90 (dst 30 and 150) plus 60
zeros. Expected success output:

```
PASS: y.bin, mismatched=0/240
PASSED
```

## 5. If something fails

- **Build fails:** paste the failing stage + the CANN version line from
  `set_env.sh` — 9.1.0 API compatibility could not be compile-checked here
  (no CANN toolchain in this VM).
- **Host UT tiling mismatch:** compare the actual string against §2 —
  the first field that differs locates the tiling field that moved. Do
  not edit the tiling code to match the old `"0 1 0 "` placeholder.
- **Device `-e` verify fails:** keep the `samples/build/` outputs; note
  how many of 240 mismatched and whether the zeros or the copied runs
  are wrong — that split points at the zero-tile path vs the run paths.
- Two small code/comment mismatches already flagged in the explanation
  (Chapter 6) are harmless as written and need no fix before running:
  `tiling_key.h` says "2 kinds" where the code correctly has 3 template
  modes, and the kernel never reads the `end`/`shape` inputs (counts
  come from dyDims by contract).

## 6. Send back

- Build / UT (after the §2 fix) / `-e` result (pass, or the failing log
  as text).
- If you submit it to CANNJudge: the submission result and per-point
  times (µs), **labelled fourbuf / 1319203**, so the gap to TBest
  (3.96 / 3.66 / 3.61 / 3.62 / 3.70 µs, avg 3.71) can be measured on
  this line — separate from the pending v9 screenshot on the old line.
- If the times land near TBest (~3.6 µs), profile test point 1 on the
  910B first (`bash build.sh -e` with msprof) before choosing the next
  change: at that scale startup + host tiling + buffer init may be most
  of the floor. Do not stack the v10 fence-drop candidates (prepared
  for the v7/v9 line) onto fourbuf untested.

No device timing was possible here (no NPU in this VM). The CPU checks
done for the explanation were: E-2 independent slow implementation vs
the package's `_numpy_impl`, 300 random cases, 0 mismatches (one
ambiguous negative-stride corner excluded, kernel unaffected); E-3 tiling
port reproduces the sample numbers (totalNum 240, blockFactor 120,
ubFactor 120, 2 blocks); E-4 RunCursor port reproduces the run structure
(2 runs of 90 at dst 30/150).
