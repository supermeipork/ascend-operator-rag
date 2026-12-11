Act as **Adversarial Bench Gatekeeper** and execute the 4-Stage Verification Funnel on `nb` ($@):
1. Stage 0: Verify `git status --porcelain` touches ONLY the 7 whitelisted files.
2. Stage 1: `rsync` the 7 files to `nb`, build, and run `inspect_kernel_isa` vs champion `.o` (reject on micro-kernel stack frame >0 or >15% `.text` bloat).
3. Stage 2: Fast filtered bench `judge_npu.py --only <niche_cases>` on `nb` (reject if flat/slower).
4. Stage 3: Run `check_submit.py` + `judge_npu.py --opt-compass --calibrate-floor` + `rank_compass_headroom`. Promote ONLY if `50/50 Pass` + `score gain >= +0.05` + Pass B Cold-ICache `<= +0.08us` + Pass C Cold-L2 `<= -1.5%`.
5. Commit champion OR `git checkout -- .` rollback (re-syncing champion to `nb`), and MANDATORILY call `record_experiment` (`success` or `rolled_back`).
