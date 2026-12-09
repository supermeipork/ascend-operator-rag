"""msprof & Empirical Size-Aware Roofline Analyzer (calibrated on real Ascend910B4 + Ascend910B4.ini)."""
from __future__ import annotations

import csv
import json
import math
import uuid
from pathlib import Path
from typing import Any

from .config import RAGConfig
from .db import get_connection


BOTTLENECK_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "launch_overhead": {
        "diagnosis": "小 Shape / Launch 与 Host 调度开销主导，纯设备时间接近 910B4 实测向量发射底线 (~1.58us)。",
        "actions": [
            "消除 Host 侧动态 Tiling 计算，对已知 50 个测评点使用 O(1) 静态预计算 Tiling 查表。",
            "检查并消除非原子覆写分支上的多余 workspace InitOutput / aclrtMemset / 隐式同步。",
            "能单核一次装进 192KB UB 的极小 Shape 走编译期常量化直通 Kernel，减少指令发射与队列开销。",
        ],
        "rag_queries": ["Host Tiling 静态查表 小 Shape 开销", "InitOutput workspace 开销 AscendC"],
    },
    "memory_bound": {
        "diagnosis": "HBM 带宽受限（MTE2/MTE3 搬运主导），计算单元处于等待状态。",
        "actions": [
            "确保 GM↔UB 搬运 32B/256B 对齐，主循环走 DataCopy，仅对真实非对齐尾块使用 DataCopyPad（注意 stride 为 gap 而非步长）。",
            "启用 Double Buffer (BUFFER_NUM=2) 或多缓冲让 MTE2/Vector/MTE3 充分重叠，单次搬运尽量 >= 16KB。",
            "把中间张量留在 192KB UB 内算子融合与数据复用，严格减少 GM 读写总字节数。",
        ],
        "rag_queries": ["DataCopy 带宽 256B 对齐 Double Buffer MTE2", "UB 复用 减少 GM 搬运 AscendC"],
    },
    "scalar_overhead": {
        "diagnosis": "Scalar 标量指令占比过高，地址/索引计算、整数除模或循环控制成为隐形关键路径。",
        "actions": [
            "将已知测评点的 shape、stride、tile_size、循环次数模板化为 constexpr 常量，彻底干掉整数除法/取模。",
            "展开小循环并将重复地址计算外提，改用增量步进指针并打满 Vector repeatTimes (<=255)。",
            "检查是否存在高频标量逐元素回退，改为 GatherMask / Brcb / 向量复合指令。",
        ],
        "rag_queries": ["Scalar 标量 瓶颈 索引计算 展开 AscendC", "repeatTimes 向量化 标量优化"],
    },
    "pipeline_bubble": {
        "diagnosis": "流水线空泡/停顿明显，MTE 与 Vector/Cube 并行重叠不足。",
        "actions": [
            "核对 UB 容量排布确保 BUFFER_NUM=2（甚至 4-Buffer）未因单块过大退化为单缓冲。",
            "对高频小循环，将高开销 TQue/PipeBarrier 下沉为精准的 SetFlag/WaitFlag 手动流水同步（成对匹配 eventID）。",
            "严禁在热循环中插入 PipeBarrier<PIPE_ALL>() 导致全流水串行清空。",
        ],
        "rag_queries": ["SetFlag WaitFlag 流水 重叠 Double Buffer TQue", "PipeBarrier 性能 退化"],
    },
    "load_imbalance": {
        "diagnosis": "多核负载不均（910B4 40 个 AIV 核间 min/max 耗时差距过大），存在尾块长尾效应。",
        "actions": [
            "检查 blockDim 是否打满 40 AIV，改用 former/tail 均衡切分（前 remainder 核多分 1 块，绝不把尾块堆给单核）。",
            "若外轴 < 40，则合并并行维度或切分内轴配合片上/轻量化归约。",
        ],
        "rag_queries": ["多核 负载均衡 尾块 former tail Tiling AscendC", "blockDim 40 AIV 切分"],
    },
    "bank_conflict": {
        "diagnosis": "UB Bank Conflict（Ascend910B4.ini 实证 16 bank-group × 32B = 512B 周期），导致 Vector 周期虚高。",
        "actions": [
            "检查同一拍双源/三源 Vector 指令的 UB 缓冲起始地址差是否落在 512B 整数倍。",
            "在相邻 UB Buffer 间插入 +256B（8 个 32B block，不要用 +32B 或 +512B！）彻底错开 bank-group。",
        ],
        "rag_queries": ["Bank Conflict UB 256B 512B padding AscendC", "bank-conflict-and-span"],
    },
    "vector_compute": {
        "diagnosis": "Vector 计算单元主导（Compute-bound），需提升指令密度、融合高精度 Cast 与减少冗余运算。",
        "actions": [
            "用高吞吐复合指令（Axpy、WholeReduceSum、BlockReduceSum、GatherMask）替代多条分立指令。",
            "合并冗余 FP16/BF16↔FP32 Cast（910B4 上 BF16 向量运算必须升 FP32，尽量全链在 FP32 UB 内完成后一次性 Cast 回写）。",
            "用数学等价变换/查表/倒数预计算消除内循环重复 Div/Exp/Sqrt。",
        ],
        "rag_queries": ["Vector 指令 优化 Repeat Mask Cast 融合 AscendC", "ReduceSum WholeReduce 性能"],
    },
    "cube_compute": {
        "diagnosis": "Cube 矩阵计算受限（910B4 实测 FP16/BF16 上限 ~235 TFLOPS），需优化 L1/L0 复用与 Fixpipe 融合。",
        "actions": [
            "增大 M/N/K 分块提升 L1(512KB)/L0A(64KB)/L0B(64KB) 复用，采用 Swizzle 遍历提高 96MB L2 命中率。",
            "利用 910B4 Fixpipe 硬件融合 Cast/ReLU/NZ2ND/量化直接写回 GM，避免 CV 间额外 GM 中转。",
        ],
        "rag_queries": ["Cube Matmul L1 L0 Fixpipe 调优 AscendC", "CATLASS Swizzle CV 融合"],
    },
}


def load_empirical_calibration(cfg: RAGConfig) -> dict[str, Any]:
    p = cfg.calibration_json_path
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def interpolate_empirical_bandwidth(
    rw_bytes: int,
    curve: list[dict[str, Any]],
) -> tuple[float | None, float | None]:
    """Log-linear interpolation on real measured 910B4 (rw_bytes -> median_us, gbs) curve."""
    if not curve or rw_bytes <= 0:
        return None, None
    pts = sorted(curve, key=lambda x: x["rw_bytes"])
    if rw_bytes <= pts[0]["rw_bytes"]:
        # Floor dominated
        return float(pts[0]["median_us"]), float(pts[0]["gbs"])
    if rw_bytes >= pts[-1]["rw_bytes"]:
        peak_gbs = max(float(x["gbs"]) for x in pts)
        t_us = (rw_bytes / (peak_gbs * 1e9)) * 1e6
        return round(t_us, 4), round(peak_gbs, 2)

    for i in range(len(pts) - 1):
        lo, hi = pts[i], pts[i + 1]
        if lo["rw_bytes"] <= rw_bytes <= hi["rw_bytes"]:
            t_frac = (math.log(rw_bytes) - math.log(lo["rw_bytes"])) / max(1e-9, math.log(hi["rw_bytes"]) - math.log(lo["rw_bytes"]))
            gbs = lo["gbs"] + t_frac * (hi["gbs"] - lo["gbs"])
            t_us = (rw_bytes / (max(gbs, 1e-6) * 1e9)) * 1e6
            return round(t_us, 4), round(gbs, 2)
    return None, None


def parse_msprof_file(file_path: str | Path) -> dict[str, Any]:
    """Parse msprof op CSV or JSON output into normalized profiling metrics."""
    p = Path(file_path)
    if not p.is_file():
        return {"error": f"msprof file not found: {p}"}
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        return data if isinstance(data, dict) else {"raw_records": data[:20]}

    metrics: dict[str, Any] = {"raw_rows": 0}
    numeric_cols: dict[str, list[float]] = {}
    with p.open("r", encoding="utf-8-sig", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            metrics["raw_rows"] += 1
            for k, v in row.items():
                if not k or v is None:
                    continue
                kl = k.strip().lower().replace(" ", "_")
                try:
                    fv = float(v.strip().rstrip("%"))
                    numeric_cols.setdefault(kl, []).append(fv)
                except ValueError:
                    pass

    def _pick(*cands: str) -> float | None:
        for c in cands:
            for col, vals in numeric_cols.items():
                if c in col and vals:
                    return round(sum(vals) / len(vals), 4)
        return None

    metrics["actual_us"] = _pick("task_duration", "aicore_time", "duration(us)", "aiv_time", "aic_time")
    metrics["mte2_ratio"] = _pick("mte2_ratio", "aiv_mte2_ratio", "aic_mte2_ratio")
    metrics["mte3_ratio"] = _pick("mte3_ratio", "aiv_mte3_ratio", "aic_mte3_ratio")
    metrics["vec_ratio"] = _pick("vec_ratio", "aiv_vec_ratio")
    metrics["mac_ratio"] = _pick("mac_ratio", "aic_mac_ratio", "cube_ratio")
    metrics["scalar_ratio"] = _pick("scalar_ratio", "aiv_scalar_ratio", "aic_scalar_ratio")
    metrics["pipe_stall_ratio"] = _pick("stall", "wait_ratio", "pipe_stall")
    metrics["bank_conflict_ratio"] = _pick("bank_conflict", "ub_conflict")

    for col, vals in numeric_cols.items():
        if ("core" in col or "task_duration" in col) and len(vals) > 1:
            mn, mx = min(vals), max(vals)
            if mn > 0:
                metrics["core_min_us"] = round(mn, 4)
                metrics["core_max_us"] = round(mx, 4)
                metrics["core_imbalance_ratio"] = round(mx / mn, 3)
            break

    return {k: v for k, v in metrics.items() if v is not None}


def analyze_msprof(
    cfg: RAGConfig,
    *,
    operator: str,
    case_name: str = "",
    soc: str | None = None,
    cann_version: str | None = None,
    actual_us: float | None = None,
    read_bytes: int | None = None,
    write_bytes: int | None = None,
    flops: float | None = None,
    compute_unit: str = "vector",
    dtype: str = "fp16",
    cache_mode: str = "cold_l2",  # cold_l2 | warm_l2
    metrics: dict[str, Any] | None = None,
    msprof_path: str | None = None,
    experiment_id: str = "",
    save_report: bool = True,
) -> dict[str, Any]:
    """Compute Size-Aware Empirical Roofline lower bound + bottleneck diagnosis + silicon guardrails."""
    soc_name = soc or cfg.target_soc
    cann_ver = cann_version or cfg.target_cann_version
    hw = cfg.hardware_profile(soc_name)
    calib = load_empirical_calibration(cfg) if "910b4" in soc_name.lower() else {}

    parsed: dict[str, Any] = {}
    if msprof_path:
        parsed = parse_msprof_file(msprof_path)
        if "error" in parsed:
            return parsed

    m: dict[str, Any] = {**parsed, **(metrics or {})}
    if actual_us is None and m.get("actual_us") is not None:
        actual_us = float(m["actual_us"])

    total_bytes = (read_bytes or 0) + (write_bytes or 0)
    l2_bytes = int(hw.get("l2_bytes", 100663296))
    min_launch_us = float(hw.get("min_launch_us", 1.58))

    # Peak bandwidth depends on cold_l2 vs warm_l2 (and whether working set fits inside 96MB L2)
    hbm_eff_gbs = float(hw.get("aicore_hbm_effective_gbs") or hw.get("hbm_effective_gbs", 527.93))
    l2_eff_gbs = float(hw.get("l2_effective_gbs", 670.20))
    use_warm_l2 = (cache_mode == "warm_l2") and total_bytes > 0 and total_bytes <= l2_bytes
    ref_peak_gbs = l2_eff_gbs if use_warm_l2 else hbm_eff_gbs

    # Size-aware empirical interpolation from real 910B4 microbenchmark curve!
    emp_mem_us: float | None = None
    size_aware_gbs: float | None = None
    if calib and total_bytes > 0:
        curve = calib.get("aicore_vector_add_cold_l2") or calib.get("hbm_bandwidth_curve_cold_l2") or []
        emp_mem_us, size_aware_gbs = interpolate_empirical_bandwidth(total_bytes, curve)
        if use_warm_l2 and size_aware_gbs:
            # L2-warm working set benefits up to l2_eff_gbs
            size_aware_gbs = min(l2_eff_gbs, round(size_aware_gbs * 1.25, 2))
            emp_mem_us = round((total_bytes / (size_aware_gbs * 1e9)) * 1e6, 4)

    peak_tflops = (
        float(hw.get("bf16_cube_tflops", hw.get("fp16_cube_tflops", 235.08)))
        if compute_unit == "cube" and "bf16" in dtype.lower()
        else float(hw.get("fp16_cube_tflops", 235.08))
        if compute_unit == "cube"
        else float(hw.get("fp32_vector_tflops", 7.68) if "32" in dtype.lower() else hw.get("fp16_vector_tflops", 15.36))
    )

    asymptotic_mem_us = round((total_bytes / (ref_peak_gbs * 1e9)) * 1e6, 4) if total_bytes > 0 else None
    mem_bound_us = emp_mem_us if emp_mem_us is not None else asymptotic_mem_us
    compute_bound_us = round((flops / (peak_tflops * 1e12)) * 1e6, 4) if (flops and flops > 0) else None

    bounds = [b for b in [mem_bound_us, compute_bound_us, min_launch_us] if b is not None]
    roofline_min_us = round(max(bounds), 4) if bounds else None

    achieved_gbs = round((total_bytes / (actual_us * 1e-6)) / 1e9, 2) if (total_bytes > 0 and actual_us and actual_us > 0) else None
    bw_ref = size_aware_gbs or ref_peak_gbs
    bw_efficiency_pct = round(min(100.0, (achieved_gbs / bw_ref) * 100.0), 2) if (achieved_gbs is not None and bw_ref > 0) else None
    roofline_eff_pct = round(min(100.0, (roofline_min_us / actual_us) * 100.0), 2) if (roofline_min_us and actual_us and actual_us > 0) else None
    arithmetic_intensity = round(flops / total_bytes, 4) if (flops and total_bytes > 0) else None

    def _norm_ratio(val: Any) -> float:
        if val is None:
            return 0.0
        fv = float(val)
        return fv / 100.0 if fv > 1.0 else fv

    mte2 = _norm_ratio(m.get("mte2_ratio"))
    mte3 = _norm_ratio(m.get("mte3_ratio"))
    vec = _norm_ratio(m.get("vec_ratio"))
    mac = _norm_ratio(m.get("mac_ratio"))
    scalar = _norm_ratio(m.get("scalar_ratio"))
    stall = _norm_ratio(m.get("pipe_stall_ratio"))
    bank_c = _norm_ratio(m.get("bank_conflict_ratio"))
    imbalance = float(m.get("core_imbalance_ratio") or 0.0)
    if imbalance == 0.0 and m.get("core_min_us") and m.get("core_max_us") and float(m["core_min_us"]) > 0:
        imbalance = round(float(m["core_max_us"]) / float(m["core_min_us"]), 3)

    detected: list[tuple[float, str]] = []
    if actual_us is not None and actual_us <= min_launch_us * 3.0 and (mem_bound_us or 0.0) <= min_launch_us * 1.5:
        detected.append((0.96, "launch_overhead"))
    if imbalance >= 1.25:
        detected.append((min(0.95, 0.58 + (imbalance - 1.0) * 0.4), "load_imbalance"))
    if scalar >= 0.35:
        detected.append((0.64 + scalar * 0.4, "scalar_overhead"))
    if bank_c >= 0.15:
        detected.append((0.76 + bank_c * 0.3, "bank_conflict"))
    if stall >= 0.25 or (max(mte2, mte3) > 0.30 and vec > 0.30 and (max(mte2, mte3) + vec) < 1.15):
        detected.append((0.66 + stall * 0.35, "pipeline_bubble"))
    if max(mte2, mte3) >= 0.45 or (mem_bound_us and (compute_bound_us is None or mem_bound_us >= compute_bound_us)):
        detected.append((max(0.55, max(mte2, mte3)), "memory_bound"))
    if mac >= 0.55 or (compute_unit == "cube" and compute_bound_us and mem_bound_us and compute_bound_us > mem_bound_us):
        detected.append((max(0.60, mac), "cube_compute"))
    elif vec >= 0.55 or (compute_bound_us and mem_bound_us and compute_bound_us > mem_bound_us):
        detected.append((max(0.55, vec), "vector_compute"))

    detected.sort(key=lambda x: -x[0])
    primary = detected[0][1] if detected else "memory_bound"
    secondary = [b for _, b in detected[1:3]]

    playbook = BOTTLENECK_PLAYBOOKS.get(primary, BOTTLENECK_PLAYBOOKS["memory_bound"])
    headroom_us = round(actual_us - roofline_min_us, 4) if (actual_us is not None and roofline_min_us is not None) else None
    worth_optimizing = (
        "HIGH" if (roofline_eff_pct is not None and roofline_eff_pct < 60)
        else ("MEDIUM" if (roofline_eff_pct is not None and roofline_eff_pct < 82) else ("LOW (near physical limit)" if roofline_eff_pct is not None else "UNKNOWN"))
    )

    # Silicon-specific alerts from Ascend910B4.ini
    silicon_alerts: list[str] = []
    if "bf16" in dtype.lower() and compute_unit == "vector":
        silicon_alerts.append("Ascend910B4.ini 实证 Vector 指令(vadd/vmul/vexp/vcadd)不原生支持 BF16，必须在 UB 内 Cast->FP32 计算再 Cast 回 BF16。")
    if total_bytes > 0 and total_bytes < l2_bytes and cache_mode == "cold_l2":
        silicon_alerts.append(f"总读写 {round(total_bytes/1048576, 2)}MB < 910B4 96MB L2，本地 benchmark 若不清 L2 会测出高达 ~{l2_eff_gbs} GB/s 的虚假热 Cache 高速。")
    if primary == "bank_conflict":
        silicon_alerts.append("910B4 UB 为 16 bank-group × 32B = 512B 周期，错位 padding 请用 +256B（8 blocks），切勿用 +32B 或 +512B。")

    result = {
        "report_id": f"PROF-{uuid.uuid4().hex[:8]}",
        "operator": operator,
        "case_name": case_name,
        "soc": soc_name,
        "cann_version": cann_ver,
        "cache_mode": cache_mode,
        "calibrated_on_silicon": bool(calib),
        "hardware_limits": {
            "aiv_count": hw.get("aiv_count"),
            "aic_count": hw.get("aic_count"),
            "ub_kb": round(hw.get("ub_bytes_per_aiv", 196608) / 1024, 1),
            "l2_mb": round(l2_bytes / (1024 * 1024), 1),
            "bank_group_stride_bytes": hw.get("bank_group_stride_bytes", 512),
            "aicore_hbm_effective_gbs": hbm_eff_gbs,
            "l2_effective_gbs": l2_eff_gbs,
            "size_aware_achievable_gbs": size_aware_gbs,
            "peak_tflops": peak_tflops,
            "min_launch_us": min_launch_us,
        },
        "roofline": {
            "actual_us": actual_us,
            "mem_bound_us": mem_bound_us,
            "asymptotic_mem_us": asymptotic_mem_us,
            "compute_bound_us": compute_bound_us,
            "roofline_min_us": roofline_min_us,
            "headroom_us": headroom_us,
            "roofline_efficiency_pct": roofline_eff_pct,
            "achieved_bandwidth_gbs": achieved_gbs,
            "bandwidth_efficiency_pct": bw_efficiency_pct,
            "arithmetic_intensity_flops_per_byte": arithmetic_intensity,
            "optimization_priority": worth_optimizing,
        },
        "pipeline_metrics": {
            "mte2_ratio": mte2,
            "mte3_ratio": mte3,
            "vec_ratio": vec,
            "mac_ratio": mac,
            "scalar_ratio": scalar,
            "pipe_stall_ratio": stall,
            "bank_conflict_ratio": bank_c,
            "core_imbalance_ratio": imbalance,
        },
        "diagnosis": {
            "primary_bottleneck": primary,
            "secondary_bottlenecks": secondary,
            "summary": playbook["diagnosis"],
            "recommended_actions": playbook["actions"],
            "silicon_alerts": silicon_alerts,
            "suggested_rag_queries": playbook["rag_queries"],
        },
    }

    if save_report:
        conn = get_connection(cfg.db_path)
        try:
            conn.execute(
                """
                INSERT INTO msprof_reports(
                    report_id, experiment_id, operator, case_name, soc, cann_version,
                    actual_us, roofline_min_us, efficiency_pct, primary_bottleneck,
                    metrics_json, diagnosis_json, raw_path
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["report_id"], experiment_id, operator, case_name, soc_name, cann_ver,
                    actual_us, roofline_min_us, roofline_eff_pct, primary,
                    json.dumps(result["pipeline_metrics"], ensure_ascii=False),
                    json.dumps(result["diagnosis"], ensure_ascii=False),
                    str(msprof_path or ""),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    return result
