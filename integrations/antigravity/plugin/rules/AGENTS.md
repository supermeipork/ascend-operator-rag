# Ascend 910B4 Extreme Operator Optimization — First-Principles Engineering Rules

When optimizing any Ascend CANN / AscendC / Triton-Ascend operator in Antigravity:

## 1. Silicon Physics First (Verified on Live Ascend910B4 + CANN 9.2.1)
- **Hardware**: 20 AIC + 40 AIV (`NpuArch=2201`, Rated Freq `1650 MHz`), `192 KB UB/AIV`, `512 KB L1/AIC`, `96 MiB L2`, `1,088 GB/s` real cold-L2 HBM peak (`msprof op`), `235 TFLOPS` FP16/BF16 Cube.
- **UB Bank-Group (512B cycle)**: `+0/+32/+64/+128/+512/+1024B` collide; **`+256B` or `+768B` gives 1.82× real speedup** on dual-source Vector loops.
- **Sync Overhead**: `TQue EnQue/DeQue` is **2.53× slower** than paired `SetFlag/WaitFlag` in hot small-tile loops; `PipeBarrier<PIPE_ALL>()` adds **+35.3%** penalty.
- **DMA Granularity**: Merge GM↔UB transfers to `>= 4KB–16KB` (`16KB=643 GB/s` vs `256B=158 GB/s`, 4.1× faster); aligned `DataCopyPad >= 16KB` has 0% penalty, misaligned 256B drops to `132 GB/s`.
- **Silicon Dtype Limits**: `Ascend910B4.ini` confirms BF16 has NO native Vector math (must `Cast` → FP32 → compute → `Cast`); `vtranspose` is 16-bit only.

## 2. Mandatory Tool Protocol (Zero Hallucination, Zero Repeated Failures)
1. **Start every optimization round with `build_optimization_brief`** — pass the Hardware State Vector (`operator, case_name, shape, dtype, actual_us, read_bytes, write_bytes, msprof_metrics/msprof_path`) to get Empirical Roofline $T_{\min}$, Tabu List (past failures), Cross-Op Motif Causal Rules, and Tier-5 CANN 9.2.1 Header Guardrails in one ~2k-token brief.
2. **Never guess AscendC API signatures or struct units** — verify with `lookup_cann_header` (11,310 real CANN 9.2.1 header declarations).
3. **Always audit before compiling** — run `audit_ascendc_kernel` on modified `.cpp/.h` kernels to catch UB > 192KB overflow, 512B bank conflicts, `PipeBarrier<PIPE_ALL>()` in loops, unbalanced `SetFlag/WaitFlag`, and hot-loop scalar `/` `%` before spending 30s compiling.
4. **Record EVERY tested round via `record_experiment`** — including `failed` and `rolled_back` attempts with exact `git_commit`, `hypothesis`, `per_shape_results`, and `failure_reason`.
5. **Never overfit input values** — specialize shape/tiling/constexpr templates and $O(1)$ dispatch tables, but verify correctness across zeros, extremes, boundaries, and multiple random seeds.
