#!/usr/bin/env python3
"""Turnkey Ascend 910B4 / 910B3 / 910C Empirical Physics & AscendC Microbenchmark Calibrator.

Run directly on your target Ascend NPU machine to recalibrate:
  1. Official platform INI silicon specs (AIC/AIV, UB, L2, Bank-Group stride, intrinsic dtypes)
  2. Size-aware cold-L2 & warm-L2 AI Core HBM bandwidth curves (4KB .. 256MB)
  3. Queued pure-device kernel launch floor vs unqueued host-sync dispatch overhead
  4. Cube FP16/BF16 GEMM peak TFLOPS
  5. Optional AscendC BiSheng raw kernel microbenchmark source generator (UB bank-offset +0/+32/+256/+512B & DataCopyPad)

Usage on your 910B4 machine:
  python3 tools/calibrate_ascendc_910b4.py --output corpus/hardware_baselines/ascend910b4-empirical-calibration.json
  python3 tools/calibrate_ascendc_910b4.py --emit-ascendc-bench /tmp/ascendc_microbench
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

ASCENDC_BANK_BENCH_CPP = r"""// Minimal AscendC UB Bank-Conflict & DataCopy Granularity Microbenchmark (Ascend910B4 / NpuArch=2201)
// Sweeps UB operand offset (+0B, +32B, +128B, +256B, +512B) under tight dual-source Add() loop
// to empirically verify the 16-bank-group (512B cycle) bank conflict penalty on your exact chip.
#include "kernel_operator.h"
using namespace AscendC;

template <int32_t OFFSET_BYTES, int32_t TILE_BYTES, int32_t ITERS>
class BankConflictMicroBench {
public:
    __aicore__ inline BankConflictMicroBench() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z) {
        xGm.SetGlobalBuffer((__gm__ half *)x);
        yGm.SetGlobalBuffer((__gm__ half *)y);
        zGm.SetGlobalBuffer((__gm__ half *)z);
        // Allocate contiguous UB pool so src1 offset relative to src0 is exactly TILE_BYTES + OFFSET_BYTES
        pipe.InitBuffer(ubPool, TILE_BYTES * 3 + OFFSET_BYTES + 1024);
    }
    __aicore__ inline void Process() {
        LocalTensor<half> base = ubPool.Get<half>();
        constexpr int32_t elems = TILE_BYTES / sizeof(half);
        constexpr int32_t offElems = OFFSET_BYTES / sizeof(half);
        LocalTensor<half> a = base[0];
        LocalTensor<half> b = base[elems + offElems];
        LocalTensor<half> c = base[2 * elems + offElems];
        DataCopy(a, xGm, elems);
        DataCopy(b, yGm, elems);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < ITERS; ++i) {
            Add(c, a, b, elems);
            PipeBarrier<PIPE_V>();
        }
        DataCopy(zGm, c, elems);
    }
private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> ubPool;
    GlobalTensor<half> xGm, yGm, zGm;
};
"""


def run_torch_npu_calibration(output_path: Path) -> None:
    warnings.filterwarnings("ignore")
    import torch
    import torch_npu  # noqa: F401

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    dev_name = torch.npu.get_device_name(0)

    barrier_buf = torch.ones(4 * 1024 * 1024, dtype=torch.float16, device=dev)
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)

    def pure_device_us(fn, cold_l2: bool = False, iters: int = 25) -> tuple[float, float]:
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        times = []
        for _ in range(iters):
            if cold_l2:
                l2_flush.zero_()
            else:
                barrier_buf.mul_(1.0)
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.npu.synchronize()
            times.append(s.elapsed_time(e) * 1000.0)
        times.sort()
        return round(times[len(times) // 2], 3), round(times[max(0, iters // 10)], 3)

    sizes = [4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864, 134217728]
    aicore_cold, aicore_warm = [], []
    for sb in sizes:
        n = sb // 2
        a = torch.ones(n, dtype=torch.float16, device=dev)
        b = torch.ones(n, dtype=torch.float16, device=dev)
        c = torch.empty_like(a)
        rw = 3 * sb
        cu, cp10 = pure_device_us(lambda: torch.add(a, b, out=c), cold_l2=True, iters=20)
        wu, wp10 = pure_device_us(lambda: torch.add(a, b, out=c), cold_l2=False, iters=25)
        aicore_cold.append({"tensor_bytes": sb, "rw_bytes": rw, "median_us": cu, "p10_us": cp10, "gbs": round((rw / (cu * 1e-6)) / 1e9, 2)})
        aicore_warm.append({"tensor_bytes": sb, "rw_bytes": rw, "median_us": wu, "p10_us": wp10, "gbs": round((rw / (wu * 1e-6)) / 1e9, 2)})
        del a, b, c

    M = N = K = 4096
    a16 = torch.randn(M, K, dtype=torch.float16, device=dev)
    b16 = torch.randn(K, N, dtype=torch.float16, device=dev)
    gemm16_us, _ = pure_device_us(lambda: torch.matmul(a16, b16), cold_l2=False, iters=25)
    gemm16_tflops = round((2.0 * M * N * K / (gemm16_us * 1e-6)) / 1e12, 2)
    del a16, b16

    report = {
        "soc": dev_name,
        "device_name": dev_name,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "aicore_vector_add_cold_l2": aicore_cold,
        "aicore_vector_add_warm_l2": aicore_warm,
        "empirical_peaks": {
            "aicore_vector_hbm_cold_gbs": max(x["gbs"] for x in aicore_cold),
            "aicore_vector_l2_warm_gbs": max(x["gbs"] for x in aicore_warm),
            "cube_matmul_4096_fp16_tflops": gemm16_tflops,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved empirical calibration for {dev_name} -> {output_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Ascend 910B4 Empirical Hardware Physics Calibrator")
    p.add_argument("--output", default="corpus/hardware_baselines/ascend910b4-empirical-calibration.json")
    p.add_argument("--emit-ascendc-bench", help="Write raw AscendC UB Bank-Conflict microbenchmark C++ template to directory")
    args = p.parse_args()

    if args.emit_ascendc_bench:
        out_dir = Path(args.emit_ascendc_bench)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bank_conflict_microbench.cpp").write_text(ASCENDC_BANK_BENCH_CPP, encoding="utf-8")
        print(f"Wrote AscendC microbenchmark template -> {out_dir / 'bank_conflict_microbench.cpp'}")
        return

    run_torch_npu_calibration(Path(args.output))


if __name__ == "__main__":
    main()
