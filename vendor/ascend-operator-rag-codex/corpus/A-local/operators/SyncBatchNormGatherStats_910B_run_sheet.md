# SyncBatchNormGatherStats (Problem 10) — 910B run sheet (CANN 9.1.0)

Package: `SyncBatchNormGatherStats_submission_1211952` (submission 1211952)
Development baseline: **CANN 9.1.0, Ascend 910B (910B3)**. The package README
allows 9.0.0 or 9.1.0, but run everything below under 9.1.0 so the result
matches the explanation document
(`sync-batch-norm-gather-stats-deep-explanation.md`).

This is the last of the problems 6–10 to get a run sheet — PReluGradUpdate,
QuantUpdateScatter, PadV3Grad and the StridedSliceGrad fourbuf package already
have theirs. No problem-10 TBest is on record yet and the package carries no
scores, so the first build / UT / `-e` run establishes the baseline; a
CANNJudge submission would measure the gap for the first time.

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
the full log — nothing later in this sheet can run without it. Note
`build.sh` fingerprints the sources and wipes `build/` when they change, so
editing a file after a successful build triggers a full rebuild, not an
incremental one.

## 2. Fix the stale host-UT expectation FIRST — otherwise `-u` will fail

The host UT's expected tiling-data string is still the template placeholder
`"0 1 0 "` (file `tests/ut/op_host/test_sync_batch_norm_gather_stats_tiling.cpp`;
its own TODO admits the values were never updated after the tiling logic
changed). The tiling key `1` in the same line is correct. As shipped,
`-u` will fail on this one comparison — that is a stale expectation, not a
tiling bug.

Before running `-u`, replace the `"0 1 0 "` in that line with the string
below (one line, trailing space included):

```
6 1 1 64 64 1 3974362539739630797 1 0 1 8 0 2 1 512 2 
```

What it is, field by field (struct order in
`op_kernel/sync_batch_norm_gather_stats_tiling_data.h`, 128-byte ABI =
16 int64 words): channels 6, worldSize 1, countSize 1, blockFactor 64,
tile 64, rowFactor 1; then momentum 0.1f + eps 1e-5f packed into one int64
word (`3974362539739630797`); runningFp32 1, countI64 0, newOutputIsFloat 1,
matrixPitch 8, countReduceTile 0, bufferDepth 2, countLoadTile 1,
maxCopyRows 512, outputDepth 2. The sample case is total_sum [1,6] fp32,
count [1] int32 = 100, mean/var [6] fp32, momentum 0.1, eps 1e-5, 64 cores,
262144 B UB: grain 256 (N < 16) gives blockDim 1, blockFactor 64, and the
tiling port (explanation experiment E-5) reproduces tile 64, rowFactor 1,
pitch 8. The packed string itself was verified in this VM by compiling the
package's own header and serialising it exactly the way the UT executor
does (`to_string<int64_t>` over the 128 raw bytes). It has **not** been
observed from a real UT run — no CANN here — so if `-u` prints a different
string, send that string back instead of editing the code to match this one.

## 3. Fix the kernel-UT fixture too — it will not compile as shipped

This is the second blocker, and it is worse than §2: the kernel UT fixture
in `tests/ut/op_kernel/test_sync_batch_norm_gather_stats.cpp` (lines
103–105) assigns three fields that do not exist in the current tiling
struct:

```cpp
tilingData->totalNum = size;
tilingData->blockFactor = size;
tilingData->ubFactor = size;
```

`totalNum` and `ubFactor` are not members of
`SyncBatchNormGatherStatsTilingData` at all (its members are channels,
worldSize, countSize, blockFactor, tile, rowFactor, momentum, eps,
runningFp32, countI64, newOutputIsFloat, matrixPitch, countReduceTile,
bufferDepth, countLoadTile, maxCopyRows, outputDepth) — verified in this VM
by a syntax-only compile against the package's own header, which fails with
`has no member named 'totalNum'` / `'ubFactor'`. Neither name appears
anywhere in `op_kernel/` or `op_host/`; they are leftovers from the
template the fixture was copied from. The kernel UT is built
unconditionally (`add_subdirectory(op_kernel)` in `tests/ut/CMakeLists.txt`),
and the `ENABLE_INNER_KERNEL_UT` flag that `tests/ut/run.sh` passes to
cmake is never read by the test source — there is no switch that skips
this. So a default `-u` fails at the kernel-UT build even after the §2
fix, and the README's "default `-u` skips the inner numeric assertions"
does not hold for this package as shipped.

Replace those three lines with the full sample tiling (same values as §2;
the kernel's `Init` reads tile, rowFactor, matrixPitch, channels,
worldSize, countSize, bufferDepth, outputDepth, countLoadTile, countI64,
countReduceTile and momentum from this struct, and `numBlocks = 1` in the
fixture already matches blockDim 1, `ICPU_SET_TILING_KEY(1)` already
matches the host key 1 for fp32):

```cpp
*tilingData = SyncBatchNormGatherStatsTilingData{};
tilingData->channels = 6;
tilingData->worldSize = 1;
tilingData->countSize = 1;
tilingData->blockFactor = 64;
tilingData->tile = 64;
tilingData->rowFactor = 1;
tilingData->momentum = 0.1f;
tilingData->eps = 1e-5f;
tilingData->runningFp32 = 1;
tilingData->countI64 = 0;
tilingData->newOutputIsFloat = 1;
tilingData->matrixPitch = 8;
tilingData->countReduceTile = 0;
tilingData->bufferDepth = 2;
tilingData->countLoadTile = 1;
tilingData->maxCopyRows = 512;
tilingData->outputDepth = 2;
```

(The value-init on the first line zeroes the struct first: the fixture's
`tiling` buffer comes from `GmAlloc`, so its contents are not known to be
zero, and the old code only ever set three fields.)

## 4. Unit tests (CPU)

```bash
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include \
  GTEST_SOURCE_DIR=/path/to/googletest \
  bash build.sh -j4 -u
```

GoogleTest is used from local source (1.14.0 suggested); nlohmann/json
3.11.3 headers are not auto-downloaded. `tests/ut/run.sh` runs, in order:
the host UT, then `sample.py generate`, then the kernel UT, then
`sample.py verify` on the kernel UT's output. What to watch for:

- **Host UT — the direct check:** the sample case above must produce
  tilingKey `1`, blockDim `1`, workspace `{0}`, and the tiling-data
  string in §2. A pass here confirms the tiling arithmetic on device
  matches the document.
- **Kernel UT — the numeric check, once §3 is applied:** it runs the
  fp32 kernel (`sync_batch_norm_gather_stats<1>`, AIV mode, 1 block) on
  the generated sample inputs and `sample.py verify` compares the four
  outputs at rtol/atol `1e-4`. Unlike the fourbuf package, this kernel UT
  *does* run the kernel and verify numbers — there is no separate
  inner-assertion switch to enable. A verify failure here is a real
  numeric mismatch, not an ambiguous fixture artefact (once §3 is fixed).
- The op_api UT needs a device context and is skipped by default; run it
  only after the RUN package is built, with
  `RUN_OP_API_UT=1 DEVICE_ID=0 bash build.sh -u`.

## 5. Device example (first NPU test point only)

```bash
DEVICE_ID=0 bash build.sh -j4 -e
```

This rebuilds the RUN package, runs the aclnn example on device 0, and
verifies against `reference.py`. The first (only) sample in `samples/` is
total_sum [1,6] fp32 (uniform 100–500, seed 42), total_square_sum [1,6]
fp32 (1000–5000), sample_count [100] int32, mean/variance [6] fp32
(1–10), momentum 0.1, eps 1e-5, tolerance rtol/atol `1e-4`. Expected
success output:

```
PASS: batch_mean.bin, mismatched=0/6
PASS: batch_invstd.bin, mismatched=0/6
PASS: new_mean.bin, mismatched=0/6
PASS: new_variance.bin, mismatched=0/6
PASSED
```

## 6. If something fails

- **Build fails:** paste the failing stage + the CANN version line from
  `set_env.sh` — 9.1.0 API compatibility could not be compile-checked here
  (no CANN toolchain in this VM).
- **Host UT tiling mismatch:** compare the actual string against §2 —
  the first field that differs locates the tiling field that moved. Do
  not edit the tiling code to match the old `"0 1 0 "` placeholder.
- **Kernel UT fails to compile:** that is §3, not a kernel bug — apply
  the fixture replacement and rebuild `-u` from clean (`--make_clean`
  first if cmake cached the failure).
- **Device `-e` verify fails:** keep the `samples/build/` outputs; note
  *which* of the four outputs mismatched — batch_mean/batch_invstd point
  at the stats path, new_mean/new_variance at the running-update path
  (new_var uses the Bessel factor `n/(n-1)` on the batch term only).
  Remember the fp16-grid quirk from the explanation: the 910B built-in
  runs an fp16 kernel, so inputs are rounded to the fp16 grid and outputs
  come back on it — a golden computed in pure fp32 will disagree, and the
  package's `reference.py` is the one aligned against device cases.
- Two discrepancies already flagged in the explanation need no fix before
  running, but will bite if you try other shapes: infershape is STRICTER
  than tiling (it requires sum exactly 2-D and count `[N]` with
  count.dim0 == N — the `[C]` 1-D form and count `[1]` with N > 1 pass
  tiling but fail infershape); and `reference.py` only models the
  N = 1 / sample_count[0] view, while the kernel sums all rows and all
  counts. Also, if you ever test n = 1: new_variance = inf is deliberate
  (the `n/(n-1)` coefficient), not a bug.
- The two compile-time A/B switches in the tiling file
  (`SBNGS_ENABLE_LARGE_COUNT_VECTOR`, `SBNGS_ENABLE_FP16_TRIPLE`) both
  default to 1 and change nothing for this sample (the triple needs fp16
  with rows ≥ 128; the vector path needs counts ≥ 4096). Leave them alone
  for the first run.

## 7. Send back

- Build / UT (after the §2 and §3 fixes) / `-e` result (pass, or the
  failing log as text).
- If you submit it to CANNJudge: the submission result and per-point
  times (µs), **labelled SyncBatchNormGatherStats / 1211952**. There is
  no problem-10 TBest on record, so those times set the baseline and the
  gap gets measured from them — say which test points they are, since the
  package's own sample is only the first NPU test point.

No device timing was possible here (no NPU in this VM). The CPU checks
done for the explanation were: E-1 hand case matches (outputs visibly on
the fp16 grid); E-2 fp16-grid demo (sumsq 10000.01 → fp16 10000 → var 0 →
invstd 316.25 vs pure-fp32 95.35); E-3 independent per-channel impl vs
reference, 300 random cases, worst rel diff 5.7e-04 (< 1 fp16 ulp);
E-3b N ∈ {2,3,5} row-order accumulation on grid values matches exactly;
E-4 count = 1 → new_var inf; E-5 tiling port reproduces the sample fields
(C = 6 → blockDim 1, tile 64, pitch 8, key 1) — the same fields §2 and §3
are built from.
