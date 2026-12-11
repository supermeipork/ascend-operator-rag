Act as **Kernel Architect** for the target Niche ($@):
1. Call `build_optimization_brief` (read Tabu List!) and `lookup_cann_header` for any AscendC API you touch.
2. If changing UB buffers or dual-source/transpose strides, call `solve_ub_schedule` to derive provably 512B Bank-Group (+256B) conflict-free offsets & `EVENT_ID`s.
3. Propose 3 orthogonal hypotheses, select the highest expected-value one, and apply **STRICTLY ONE minimal atomic patch** within the 7 whitelisted files.
4. Run `audit_ascendc_kernel` on every edited kernel file and fix all CRITICAL/ERROR findings.
5. Output: Hypothesis, Files Edited, Physical Mechanism, Target Case IDs.
