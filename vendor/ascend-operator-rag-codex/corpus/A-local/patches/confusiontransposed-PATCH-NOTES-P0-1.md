# ConfusionTransposeD P0-1 — FAST UB 5,120 B → 16 KiB: CORRECTION, do not run on the 910B

**Base:** `ConfusionTransposeD_R6S_split_rows_910B.zip` (R6S split_rows, 910B / CANN 9.1.0)
**Patch:** `ConfusionTransposeD_R6S_P0_FAST_16KiB_910B.zip` (same `code/` layout as the original)
**Reproduce it:** `python3 apply_patch.py <original-zip> <out-dir>` — verified: re-running the
script from the original reproduces the shipped zip exactly (`diff -r` clean).
**Check the routing maths:** `python3 compare.py work/orig.txt work/patched.txt`
after compiling `driver.cpp` against the original and patched headers
(`g++ -std=c++17 -O2 -I<tree>/code/op_host driver.cpp -o driver`) — no CANN/NPU needed.

## The correction to the directions doc (02-ConfusionTransposeD, P0-1)

The directions said raising `CTD_FAST_UB_BYTES` 5,120 B → 16 KiB would move copy points
whose per-core chunk is 5–16 KiB onto the FAST path. Implementing it and driving the
real host routing (`MakePlan` / `MakeFastPlan` / `MakeBucketPlan` from
`confusion_transpose_d_plan.h`) over **12,366 shapes** — rank 1–4, bytes 1/2/4/8,
identity and swapped-axis perms, cores 8/20/40, UB 192/256 KiB — shows it does not:

| Routing change (orig → 16 KiB) | Shapes |
|---|---|
| FAST → FAST (unchanged, zero task/block changes) | 8,284 |
| BUCKET → BUCKET (unchanged) | 2,348 |
| GENERAL → BUCKET | **136 — all at cores = 8, none at cores 20 or 40** |
| GENERAL → GENERAL | 1,598 |
| **→ FAST** | **0** |

Testing **32 KiB** as well (`work/k32`, same driver) gives the *identical* 136 shapes:
even 32 KiB moves nothing at 20/40 cores and nothing to FAST anywhere.

## Why the UB constant does not bind FAST

- **Identity shapes collapse to rank 1** in `MakePlanFromShape` (contiguous axes merge),
  so the FAST chunk is ≈ total/cores — at most 32 KiB/8 ≈ 4 KiB, already under 5,120 B.
- **The FAST total cap (32 KiB) binds first.** With total ≤ 32 KiB, the task-count
  gate (`tasks ≤ maxBlocks`) is already satisfiable: `tasks ≈ outer·axis·rowPitch/5,120 ≤ 6.4`
  before ceiling effects, and the group is capped by the hardcoded `32` and by
  `copyGroupRows` before the UB term `CTD_FAST_UB_BYTES / rowPitch` ever binds.
- The constant only binds **BUCKET's** `rowsPerCore = min(…, CTD_FAST_UB_BYTES / pitch, …)`:
  for row pitches above 5,120 B, `rowsPerCore` falls below 2 and `MakeBucketPlan` fails,
  so those shapes fall to the general path. At 16 KiB they take BUCKET instead
  (per-task UB 6,144–8,192 B in the moved shapes). That is a real but narrow effect —
  large-pitch, rank ≥ 3 copy shapes, and only when the task-count gate is tight,
  which in this sweep happens only at 8 cores.

## Why it matters: the 910B has ≥ 20 AIV cores

Public estimates of the 910B's core count vary and Huawei publishes no core count:
one characterisation lists 20 AI cores / 40 vector cores per die, die-teardown
analysis counts ~25 AI cores, and one paper reports 24 on its test machine. The
sweep covers 8, 20 and 40 cores, and at **both 20 and 40 the patch moves nothing**.
So **do not spend a 910B build/test cycle on this patch**: on the 910B it is
expected to change no routing and no timing.

The zip is kept for one case only: if a judge point runs on a device (or a UT-style
8-core config) where `GetCoreNumAiv()` returns 8, the 136 moved shapes — large-pitch
permuted copy shapes such as `[16,8,128]` fp32, `[8,16,512]` int8 — would move from
the general path to BUCKET. If you do run it there, the A/B is the usual ≥20 runs,
medians, keep only if the moved family gains >3%.

## Safety, if it is ever run

- Host and kernel share the one constant (`MakeFastPlan` / `MakeBucketPlan` /
  `confusion_transpose_d_tiling.cpp` gate / `CopySmall` / `CopyBuckets` UB tensors),
  so routing and UB allocation move together; no second constant to keep in sync.
- The host-UT / kernel-UT sample (`[2,3,4,5]` fp32) is **bit-identical**: FAST, key 6,
  8 blocks, tasks exactly as the UT expects (sources 0,5,10,15,60,65,70,75). No UT
  change is needed.
- Driver invariant holds on all 12,366 shapes in all three builds (0 check failures):
  every FAST/BUCKET task's UB footprint is ≤ the constant in force.

## What would actually widen FAST (not attempted here)

The binding constraints are `CTD_FAST_MAX_BYTES` (32 KiB total — cannot simply be
raised: FAST tasks encode source/target as `uint16_t`, so 32,768 elements is already
the safe max for 1-byte types) and the hardcoded group cap of 32 in `MakeFastPlan`.
Either needs a larger, separately verified change. The P0 that *does* move points on
the 910B is P0-2 — see `PATCH-NOTES-P0-2.md` and
`ConfusionTransposeD_R6S_P0_ScalarFree_910B.zip` in this folder.
