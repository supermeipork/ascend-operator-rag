"""msprof & Roofline Model Analyzer for Ascend 910B4 / 910B3 / 910C."""
from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path
from typing import Any

from .config import RAGConfig
from .db import get_connection


BOTTLENECK_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "launch_overhead": {
        "diagnosis": "小 Shape / Launch 与 Host 调度开销主导，实际耗时接近最小 Kernel Launch 下界。",
        "actions": [
            "消除 Host 侧动态 Tiling 计算，对已知 50 个测评点使用 O(1) 静态预计算 Tiling 查表。",
            "检查并消除多余的 workspace InitOutput / aclrtMemset / 隐式同步。",
            "评估将多个小操作融合进单次 Kernel Launch，或直接编译期常量化小 shape 分支。",
        ],
        "rag_queries": ["Host Tiling 开销 优化 静态", "InitOutput workspace 开销 AscendC"],
    },
    "memory_bound": {
        "diagnosis": "HBM 带宽受限（MTE2/MTE3 搬运主导），计算单元处于等待状态。",
        "actions": [
            "确保 GM↔UB 搬运 32B/256B 对齐，优先用 DataCopy 替代非必要 DataCopyPad，单次连续搬运尽量 ≥ 16KB。",
            "启用 Double Buffer (BUFFER_NUM=2) 或多缓冲，配合流水让 MTE2/Vector/MTE3 充分重叠。",
            "检查是否存在重复读写 GM 的中间结果，改为 UB 内算子融合与数据复用。",
        ],
        "rag_queries": ["DataCopy 带宽 256B 对齐 Double Buffer MTE2", "UB 复用 减少 GM 搬运 AscendC"],
    },
    "scalar_overhead": {
        "diagnosis": "Scalar 标量指令占比过高，地址/索引计算、除模运算或循环控制成为隐形瓶颈。",
        "actions": [
            "将已知测评点的 shape、stride、tile_size、循环次数模板化为编译期常量（constexpr），消除整数除法与取模。",
            "展开小循环并提升重复的地址偏移计算到循环外，或用增量步进指针替代乘法索引。",
            "合并短向量发射，打满 Vector 指令 repeatTimes（最大 255）减少标量发射次数。",
        ],
        "rag_queries": ["Scalar 标量 瓶颈 索引计算 展开 AscendC", "repeatTimes 向量化 标量优化"],
    },
    "pipeline_bubble": {
        "diagnosis": "流水线空泡/停顿明显，MTE 与 Vector/Cube 并行重叠不足。",
        "actions": [
            "检查 TQue 深度与 Double Buffer 是否正确生效，确保 CopyIn / Compute / CopyOut 三级流水无串行依赖。",
            "对高频小循环，将高开销的 TQue/PipeBarrier 下沉为精准的 SetFlag/WaitFlag 手动流水同步。",
            "核对 UB 容量排布，避免因单块过大被迫退化回单缓冲。",
        ],
        "rag_queries": ["SetFlag WaitFlag 流水 重叠 Double Buffer TQue", "PipeBarrier 性能 退化"],
    },
    "load_imbalance": {
        "diagnosis": "多核负载不均（AIC/AIV min/max 耗时差距过大），存在严重尾块长尾效应。",
        "actions": [
            "910B4 具有 40 个 AIV 核，检查 blockDim 是否打满以及尾块（tail blocks）是否集中在少数核上。",
            "将均匀分块改为前 remainder 个核多分 1 个块（former/tail core 均衡切分），或换用更细粒度的并行轴。",
        ],
        "rag_queries": ["多核 负载均衡 尾块 former tail Tiling AscendC", "blockDim 40 AIV 切分"],
    },
    "bank_conflict": {
        "diagnosis": "疑似 UB Bank Conflict 或访存冲突，导致 Vector 周期虚高而有效吞吐偏低。",
        "actions": [
            "检查同一 Vector 指令的 src0/src1/dst UB 起始地址是否落在相同 Bank 组（32 Bank × 32B）。",
            "在相邻 UB Buffer 间插入 1~2 个 32B block 的 padding 错开 Bank 映射。",
        ],
        "rag_queries": ["Bank Conflict UB 32B 对齐 padding AscendC", "bank-conflict-and-span"],
    },
    "vector_compute": {
        "diagnosis": "Vector 计算单元主导（Compute-bound），需提升指令密度与降低冗余运算。",
        "actions": [
            "用高吞吐复合指令（如 Axpy、WholeReduce、Brcb、GatherMask）替代多条低效指令或标量回退。",
            "检查是否存在不必要的 FP16↔FP32 频繁 Cast，尽量在寄存器/UB 内合并精度转换。",
            "对可预计算的指数/倒数/查表常量进行融合或数学等价化简。",
        ],
        "rag_queries": ["Vector 指令 优化 Repeat Mask Cast 融合 AscendC", "ReduceSum WholeReduce 性能"],
    },
    "cube_compute": {
        "diagnosis": "Cube 矩阵计算受限，需优化 L1/L0A/L0B 分块复用与 Fixpipe 流水。",
        "actions": [
            "增大 M/N/K 分块提升 L1/L0 数据复用率，采用 Swizzle/大块分形布局（NZ）减少重复搬运。",
            "检查 Cube-Vector 异步协同与 L0C→GM Fixpipe 融合，避免额外回写 GM。",
        ],
        "rag_queries": ["Cube Matmul L1 L0 Fixpipe 调优 AscendC", "CATLASS Swizzle CV 融合"],
    },
}


def parse_msprof_file(file_path: str | Path) -> dict[str, Any]:
    """Parse msprof op CSV or JSON output into normalized profiling metrics."""
    p = Path(file_path)
    if not p.is_file():
        return {"error": f"msprof file not found: {p}"}

    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        return data if isinstance(data, dict) else {"raw_records": data[:20]}

    # Parse CSV (msprof op_summary / PipeUtilization / Memory / Compute)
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

    # Core imbalance from per-core duration column if present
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
    compute_unit: str = "vector",  # vector | cube
    dtype: str = "fp16",
    metrics: dict[str, Any] | None = None,
    msprof_path: str | None = None,
    experiment_id: str = "",
    save_report: bool = True,
) -> dict[str, Any]:
    """Compute Roofline lower bound + diagnose primary/secondary bottlenecks + attach optimization actions."""
    soc_name = soc or cfg.target_soc
    cann_ver = cann_version or cfg.target_cann_version
    hw = cfg.hardware_profile(soc_name)

    parsed: dict[str, Any] = {}
    if msprof_path:
        parsed = parse_msprof_file(msprof_path)
        if "error" in parsed:
            return parsed

    m: dict[str, Any] = {**parsed, **(metrics or {})}
    if actual_us is None and m.get("actual_us") is not None:
        actual_us = float(m["actual_us"])

    # 1. Roofline Model Calculation
    total_bytes = (read_bytes or 0) + (write_bytes or 0)
    hbm_eff_gbs = float(hw.get("hbm_effective_gbs", 960.0))
    min_launch_us = float(hw.get("min_launch_us", 3.5))
    peak_tflops = (
        float(hw.get("fp16_cube_tflops", 280.0))
        if compute_unit == "cube"
        else float(hw.get("fp32_vector_tflops", 8.75) if "32" in dtype.lower() else hw.get("fp16_vector_tflops", 17.5))
    )

    mem_bound_us = (total_bytes / (hbm_eff_gbs * 1e9)) * 1e6 if total_bytes > 0 else None
    compute_bound_us = (flops / (peak_tflops * 1e12)) * 1e6 if (flops and flops > 0) else None

    bounds = [b for b in [mem_bound_us, compute_bound_us, min_launch_us] if b is not None]
    roofline_min_us = round(max(bounds), 4) if bounds else None

    achieved_gbs = round((total_bytes / (actual_us * 1e-6)) / 1e9, 2) if (total_bytes > 0 and actual_us and actual_us > 0) else None
    bw_efficiency_pct = round(min(100.0, (achieved_gbs / hbm_eff_gbs) * 100.0), 2) if achieved_gbs is not None else None
    roofline_eff_pct = round(min(100.0, (roofline_min_us / actual_us) * 100.0), 2) if (roofline_min_us and actual_us and actual_us > 0) else None
    arithmetic_intensity = round(flops / total_bytes, 4) if (flops and total_bytes > 0) else None

    # 2. Bottleneck Classification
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
    if actual_us is not None and actual_us <= min_launch_us * 2.5 and (mem_bound_us or 0.0) < min_launch_us:
        detected.append((0.95, "launch_overhead"))
    if imbalance >= 1.25:
        detected.append((min(0.95, 0.55 + (imbalance - 1.0) * 0.4), "load_imbalance"))
    if scalar >= 0.35:
        detected.append((0.60 + scalar * 0.4, "scalar_overhead"))
    if bank_c >= 0.15:
        detected.append((0.75 + bank_c * 0.3, "bank_conflict"))
    if stall >= 0.25 or (max(mte2, mte3) > 0.3 and vec > 0.3 and (max(mte2, mte3) + vec) < 1.15):
        detected.append((0.65 + stall * 0.35, "pipeline_bubble"))
    if max(mte2, mte3) >= 0.45 or (mem_bound_us and (compute_bound_us is None or mem_bound_us >= compute_bound_us)):
        detected.append((max(0.55, max(mte2, mte3)), "memory_bound"))
    if mac >= 0.55 or (compute_unit == "cube" and compute_bound_us and mem_bound_us and compute_bound_us > mem_bound_us):
        detected.append((max(0.6, mac), "cube_compute"))
    elif vec >= 0.55 or (compute_bound_us and mem_bound_us and compute_bound_us > mem_bound_us):
        detected.append((max(0.55, vec), "vector_compute"))

    detected.sort(key=lambda x: -x[0])
    primary = detected[0][1] if detected else "memory_bound"
    secondary = [b for _, b in detected[1:3]]

    playbook = BOTTLENECK_PLAYBOOKS.get(primary, BOTTLENECK_PLAYBOOKS["memory_bound"])
    headroom_us = round(actual_us - roofline_min_us, 4) if (actual_us is not None and roofline_min_us is not None) else None
    worth_optimizing = (
        "HIGH" if (roofline_eff_pct is not None and roofline_eff_pct < 60)
        else ("MEDIUM" if (roofline_eff_pct is not None and roofline_eff_pct < 82) else ("LOW (near hardware limit)" if roofline_eff_pct is not None else "UNKNOWN"))
    )

    result = {
        "report_id": f"PROF-{uuid.uuid4().hex[:8]}",
        "operator": operator,
        "case_name": case_name,
        "soc": soc_name,
        "cann_version": cann_ver,
        "hardware_limits": {
            "aiv_count": hw.get("aiv_count"),
            "aic_count": hw.get("aic_count"),
            "ub_kb": round(hw.get("ub_bytes_per_aiv", 196608) / 1024, 1),
            "hbm_effective_gbs": hbm_eff_gbs,
            "peak_tflops": peak_tflops,
            "min_launch_us": min_launch_us,
        },
        "roofline": {
            "actual_us": actual_us,
            "mem_bound_us": round(mem_bound_us, 4) if mem_bound_us is not None else None,
            "compute_bound_us": round(compute_bound_us, 4) if compute_bound_us is not None else None,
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
