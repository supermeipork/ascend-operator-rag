# PadV3Grad (Problem 6) — patched A/B run sheet (CANN 9.1.0 / 910B)

Patch: `+256B` buffer offset in `Init` only (`pad_v3_grad.h`, delivered
2026-11-23 in `PadV3Grad_bank_patch_20261123.zip`). No layout, tiling, or
sync change. Baseline judge times (v1, author's own report): points 1–4 =
**12.16 / 7.81 / 13.04 / 12.46 µs** vs TBest **5.02 / 5.12 / 4.88 /
4.98 µs**. Point 5 errored on v1 (`ACL error 507035`) — that is
pre-existing, not something this patch is expected to fix.

Development baseline: **CANN 9.1.0, Ascend 910B**. The package README
allows 9.0.0 or 9.1.0; run everything below under 9.1.0 so the result
matches the analysis report
(`PadV3Grad_bank_conflict_定向分析与补丁.md`).

## 0. Environment first

```bash
source /path/to/cann/set_env.sh   # your CANN 9.1.0 set_env.sh
```

## 1. Baseline first — build and verify the UNPATCHED code

```bash
cd code
bash build.sh -j4
```

Default compute unit is `ascend910b` (hard-coded in `build.sh`). Success =
a kernel `.o` under `build/op_kernel/ascendc_kernels/binary/ascend910b/`
and a non-empty `build/custom_opp_*.run` package.

Then the correctness gates (same commands as the other run sheets):

```bash
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include \
  GTEST_SOURCE_DIR=/path/to/googletest \
  bash build.sh -j4 -u
DEVICE_ID=0 bash build.sh -j4 -e
```

`-e` runs the aclnn example on device 0 and verifies against
`samples/reference.py` (`sample.py generate` → `verify`). Expect a
clean PASS — this is the correctness baseline the patched build must
reproduce exactly.

## 2. Apply the patch (one file, Init only)

```bash
cp /path/to/pad_v3_grad.h code/op_kernel/pad_v3_grad.h
```

What changes: `bankShift = accBytes >= 1024 ? 256 : 0`, added to the
accumulator and cast buffer sizes in `Init`, so cast base moves
32768 → 33024 and load base 65536 → 66048 (fp32). The `.txt` copy in
the zip is the same file for web submission — use the `.h` for a local
build. The small-UB guard (`accBytes < 1024` → shift 0) means test
configs with tiny UB are unaffected.

`build.sh` fingerprints `op_host`/`op_kernel`/`op_api` sources and wipes
`build/` when they change, so the next build is a clean rebuild of the
patched kernel — no manual `--make_clean` needed.

## 3. Rebuild and re-verify the PATCHED code

Repeat the exact commands from §1 (`bash build.sh -j4`, then `-u`,
then `DEVICE_ID=0 bash build.sh -j4 -e`). Both builds must pass the
same correctness gates with the same outputs. Any difference here is a
regression, not a timing question — stop and keep the log.

Already verified here (CPU, package's own portable harness, production
kernel compiled as-is): **670/670 PASS in normal mode and 670/670 PASS
in strict-align mode**, max abs error 0.000732, block histogram
identical to baseline. That covers correctness; it says nothing about
device speed, which is what the A/B below settles.

## 4. Timing A/B — the part that decides

The local `-e` example prints no kernel time, so judge-style per-point
µs times are the comparison that matters:

- **Option A (preferred):** submit the baseline build and the patched
  build to CANNJudge separately — one variable at a time, no other
  change in either submission — and compare points 1–4 against the
  baseline 12.16 / 7.81 / 13.04 / 12.46 µs.
- **Option B (local):** repeat the timed run per point **≥ 20 times**
  on the same 910B, same 9.1.0 environment, and compare **medians**,
  never a single best run. Keep one msprof capture per version and
  check whether vector-pipe time actually moved.

Decision band (from the report §5):

| Outcome | Verdict |
|---|---|
| Median improves **> 3%** and msprof vector side improves | Patch holds — keep it |
| Median change within **±3%** | No gain — **revert the patch**, keep the code clean; the cross-stream congruence mechanism is not the lever here — next work is the `AddRun` serial structure (report §4) |
| Median worsens **> 3%** | Revert immediately and send the msprof — that contradicts the simulation and means the bank mapping model is missing something |

Do not batch the patch with any other change: one variable per
submission, or the result cannot be read — that is exactly what made
the earlier padding experiment unreadable.

## 5. Send back

- Baseline and patched per-point times (points 1–4; point 5 status
  too — pass, or the same `507035` error as v1).
- The msprof captures, if you took them.
- If the verdict is "no gain", say so plainly — that result is still
  useful: it closes the bank-conflict thread for this kernel and the
  next step is the v2-style resident path / row-block batching from
  report §4, not more padding.

No device timing was possible here (no NPU in this VM). Expectation,
stated in the report: the gain, if any, is likely small — each `Add`
moves little data and the kernel's time is dominated by the sync pairs
around every tiny segment load.
