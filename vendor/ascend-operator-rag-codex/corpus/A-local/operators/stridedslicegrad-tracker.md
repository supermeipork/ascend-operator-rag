# StridedSliceGrad — Test-Point Tracker

Contest: CANNJudge, 2026-11-02 to 2026-12-28 (50 test points). 39 days left as of 2026-11-19.
Platform: Ascend 910B3, CANN 9.1.0. All times in microseconds (µs), test points 1–5 only — no times for points 6–50 have been shared yet.

## Times vs TBest

| Point | TBest | v7 (1294882) | Gap v7 | v8 (1294974) | Gap v8 | v9 | Gap v9 |
|------:|------:|-------------:|-------:|-------------:|-------:|---:|-------:|
| 1 | 3.96 | 5.46 | +1.50 (+37.9%) | 5.84 | +1.88 (+47.5%) | — | — |
| 2 | 3.66 | 5.43 | +1.77 (+48.4%) | 5.52 | +1.86 (+50.8%) | — | — |
| 3 | 3.61 | 4.97 | +1.36 (+37.7%) | 5.06 | +1.45 (+40.2%) | — | — |
| 4 | 3.62 | 5.56 | +1.94 (+53.6%) | 5.63 | +2.01 (+55.5%) | — | — |
| 5 | 3.70 | 4.99 | +1.29 (+34.9%) | 4.88 | +1.18 (+31.9%) | — | — |
| **Avg** | **3.71** | **5.28** | **+1.57** | **5.39** | **+1.68** | — | — |

## What each version did

- **v7** — baseline. GPT_v6/v7 optimized package.
- **v8** — single-core for ≤4 KB shapes. **Rejected:** slower than v7 on 4 of 5 points (+0.38 / +0.09 / +0.09 / +0.07 µs; only point 5 improved, −0.11 µs). Lesson: per-core fixed costs run in parallel, so single-core does not help.
- **v9** — built from pristine v7 (tiling byte-identical). One kernel change: BuildPlan reads begin/strides via scalar GM loads for len ≤ 8 instead of 2 DMAs + MTE2_S fence. **Status: submitted to CANNJudge; result screenshot still pending.** Fill in the v9 column when it arrives — that decides the next step.
- **v10 candidates (prepared, not built):** (1) drop the trailing fence on the last tile only — StreamRuns `Fence<MTE3_MTE2>`, PackTiles `Fence<MTE3_V>`, rank-1 path `Fence<V_MTE2>`, each guarded by `if (pos + n < last)`; (2) skip ClearOutput when a tile is fully covered by runs. Honest caveat on candidate 1: code inspection alone cannot prove the kernel exit guarantees the last MTE3 write lands without that fence — it is a one-submission experiment, and CANNJudge correctness (0.00% error) would catch a lost write.

## Decision rule (agreed)

- If v9 is clearly faster than v7 → stack v10 candidate 1 on v9 and A/B.
- If v9 is about the same or slower → do not guess at v10. Profile test point 1 on the 910B first (`bash build.sh -e` with msprof) and split the time before choosing the next change. At ~3.6 µs, startup + host tiling + buffer init may be most of the floor.

## How to update

Paste new per-point times and I will fill the row, recompute gaps, and update the decision line. Keep the TBest row fixed unless the leaderboard moves.
