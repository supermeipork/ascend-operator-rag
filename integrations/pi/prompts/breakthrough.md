**BREAKTHROUGH ANTI-PRIOR MODE** for stalled Niche ($@):
Previous micro-tuning edits stalled >=3 rounds. Do NOT tweak minor constants!
1. Call `inspect_kernel_isa` on `nb` to inspect the exact compiled `dav-c220` machine code of this Niche's kernel.
2. Ignore generic `ops-nn` `TPipe/TQue` templates. Reason strictly from 910B4 silicon physics (192KB UB, 512B Bank-Group, 16KiB ICache, HBM Row-Buffer, zero-stack bare UB, split-axis / 2-step transpose / O(1) host dispatch).
3. Propose 2 radical structural redesigns, pick the cleaner verifiable one, implement STRICTLY ONE atomic patch within the 7 whitelisted files, audit with `audit_ascendc_kernel`, and hand off to `/gate`.
