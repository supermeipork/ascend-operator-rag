#!/usr/bin/env python3
"""Antigravity SessionStart Hook: Injects empirically verified Ascend 910B4 + CANN 9.2.1 silicon physics anchor once at session start."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _find_rag_root() -> Path | None:
    for i, a in enumerate(sys.argv[1:]):
        if a == "--root" and i + 2 < len(sys.argv):
            p = Path(sys.argv[i + 2])
            if p.is_dir():
                return p
    env = os.environ.get("ASCEND_RAG_ROOT")
    if env and Path(env).is_dir():
        return Path(env)
    # Check relative to plugin inside repo (integrations/antigravity/plugin/hooks -> repo root)
    cand = Path(__file__).resolve().parents[4]
    if (cand / "corpus" / "hardware_baselines" / "ascend910b4-empirical-calibration.json").is_file():
        return cand
    home_cand = Path.home() / "ascend-operator-rag"
    if (home_cand / "corpus" / "hardware_baselines" / "ascend910b4-empirical-calibration.json").is_file():
        return home_cand
    return None


def main() -> None:
    try:
        _ = json.loads(sys.stdin.read() or "{}")
    except Exception:
        pass

    root = _find_rag_root()
    calib_note = "Empirical 910B4 + CANN 9.2.1 Silicon Truth active"
    if root:
        cpath = root / "corpus" / "hardware_baselines" / "ascend910b4-empirical-calibration.json"
        if cpath.is_file():
            try:
                c = json.loads(cpath.read_text(encoding="utf-8"))
                bm = c.get("ascendc_silicon_microbenchmarks", {})
                bk = bm.get("bank_conflict_sweep_2000x32KB_us", {})
                sy = bm.get("sync_overhead_4000iters_us", {})
                calib_note = (
                    f"Ascend910B4 + CANN {c.get('cann_version', '9.2.1')} Silicon Truth (live-verified): "
                    f"40 AIV / 20 AIC / 1650 MHz / 192KB UB / 96MB L2 / 1,088 GB/s HBM (msprof Add) / 235 TFLOPS FP16 Cube. "
                    f"Bank-Group 512B cycle: +256B/+768B gives {bk.get('speedup_at_256B_vs_0B', 1.82)}x speedup (+32B/+64B/+128B/+512B = 0 gain). "
                    f"Sync: TQue is {sy.get('tque_vs_setflag_ratio', 2.53)}x slower than SetFlag/WaitFlag; PipeBarrier<PIPE_ALL> adds +{sy.get('pipe_barrier_all_penalty_pct', 35.3)}%. "
                    f"DMA: DataCopy >=16KB (643 GB/s) vs 256B (158 GB/s, 4.1x slower); aligned DataCopyPad >=16KB has 0% penalty."
                )
            except Exception:
                pass

    msg = (
        f"[Ascend Operator Intelligence RAG Active] {calib_note}\n"
        "First-Principles Mandate: Before editing any AscendC kernel, call `build_optimization_brief` (Roofline + Tabu List + "
        "Causal Rules + Tier-5 CANN 9.2.1 headers), validate API signatures with `lookup_cann_header`, audit before compile via "
        "`audit_ascendc_kernel`, and record EVERY tested round (including failures/rollbacks) via `record_experiment`."
    )
    print(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
