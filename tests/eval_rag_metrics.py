#!/usr/bin/env python3
"""Quantitative RAG Quality Evaluation Benchmark (50 real Ascend 910B4 / CANN 9.2.1 engineering queries).

Measures Recall@5, Recall@10, MRR, Tier-5 Header Hit Rate, Causal Rule Hit Rate, and latency across 5 domains:
  1. API signatures, constraints & pitfalls (10 queries)
  2. Code Graph & Host-Tiling-Kernel tracing (10 queries)
  3. 910B4 Silicon constraints & version isolation (10 queries)
  4. Historical experiments & error diagnosis (10 queries)
  5. Bottleneck diagnosis & cross-operator Motif transfer (10 queries)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from ascend_rag.config import load_config  # noqa: E402
from ascend_rag.service import AscendRAGService  # noqa: E402

BENCHMARK_CASES: list[dict[str, Any]] = [
    # --- Category 1: API signatures, constraints & pitfalls (10) ---
    {"cat": "api_truth", "mode": "header", "query": "DataCopy", "expect_any": ["DataCopy", "basic_api"]},
    {"cat": "api_truth", "mode": "header", "query": "DataCopyPad", "expect_any": ["DataCopyPad", "DataCopyExtParams"]},
    {"cat": "api_truth", "mode": "header", "query": "DataCopyExtParams", "expect_any": ["srcStride", "dstStride", "blockLen"]},
    {"cat": "api_truth", "mode": "header", "query": "SetFlag", "expect_any": ["SetFlag", "HardEvent", "eventID"]},
    {"cat": "api_truth", "mode": "header", "query": "WaitFlag", "expect_any": ["WaitFlag", "HardEvent"]},
    {"cat": "api_truth", "mode": "header", "query": "GatherMask", "expect_any": ["GatherMask"]},
    {"cat": "api_truth", "mode": "header", "query": "ReduceSum", "expect_any": ["ReduceSum"]},
    {"cat": "api_truth", "mode": "header", "query": "Fixpipe", "expect_any": ["Fixpipe"]},
    {"cat": "api_truth", "mode": "header", "query": "TPipe", "expect_any": ["TPipe", "InitBuffer"]},
    {"cat": "api_truth", "mode": "header", "query": "Intrinsic_vtranspose", "expect_any": ["float16", "uint16", "int16"]},

    # --- Category 2: Code Graph & Host-Kernel tracing (10) ---
    {"cat": "code_graph", "mode": "code", "query": "TilingData", "operator": "PadV3Grad", "expect_any": ["tiling", "PadV3Grad", "TilingData"]},
    {"cat": "code_graph", "mode": "code", "query": "DataCopy", "expect_any": ["DataCopy", "USES_API", "CopyIn", "Process"]},
    {"cat": "code_graph", "mode": "code", "query": "LayerNormV3", "operator": "LayerNormV3", "expect_any": ["LayerNorm", "tiling"]},
    {"cat": "code_graph", "mode": "code", "query": "ConcatD", "operator": "ConcatD", "expect_any": ["Concat", "DataCopy"]},
    {"cat": "code_graph", "mode": "code", "query": "ConfusionTransposeD", "operator": "ConfusionTransposeD", "expect_any": ["Transpose", "Confusion"]},
    {"cat": "code_graph", "mode": "code", "query": "StridedSliceGrad", "operator": "StridedSliceGrad", "expect_any": ["StridedSlice", "fourbuf", "DataCopy"]},
    {"cat": "code_graph", "mode": "code", "query": "CtcLossV2", "operator": "CtcLossV2", "expect_any": ["CtcLoss", "tiling"]},
    {"cat": "code_graph", "mode": "code", "query": "QuantUpdateScatter", "operator": "QuantUpdateScatter", "expect_any": ["QuantUpdateScatter", "Scatter"]},
    {"cat": "code_graph", "mode": "code", "query": "PReluGradUpdate", "operator": "PReluGradUpdate", "expect_any": ["PRelu", "Grad"]},
    {"cat": "code_graph", "mode": "code", "query": "SyncBatchNormGatherStats", "operator": "SyncBatchNormGatherStats", "expect_any": ["SyncBatchNorm", "GatherStats"]},

    # --- Category 3: 910B4 Hardware constraints & version isolation (10) ---
    {"cat": "hardware_compat", "mode": "search", "query": "Ascend910B4 UB 192KB 40 AIV", "expect_any": ["192", "910B4", "40"]},
    {"cat": "hardware_compat", "mode": "rules", "query": "Bank Conflict 512B 256B", "bottleneck": "bank_conflict", "expect_any": ["+256B", "512B", "bank-group"]},
    {"cat": "hardware_compat", "mode": "rules", "query": "910B4 HBM 带宽 96MB L2", "bottleneck": "memory_bound", "expect_any": ["1,088", "1088", "643.4", "96MB"]},
    {"cat": "hardware_compat", "mode": "rules", "query": "DataCopyPad stride gap 32B", "bottleneck": "alignment", "expect_any": ["gap", "DataCopyExtParams", "32B"]},
    {"cat": "hardware_compat", "mode": "header", "query": "Intrinsic_vadd", "expect_any": ["float16", "float32", "int32"]},
    {"cat": "hardware_compat", "mode": "header", "query": "Intrinsic_data_move_pad", "expect_any": ["bfloat16", "float16", "float32"]},
    {"cat": "hardware_compat", "mode": "header", "query": "Intrinsic_fix_pipe_pre_conv_cast", "expect_any": ["f322f16", "f322bf16"]},
    {"cat": "hardware_compat", "mode": "search", "query": "32B 对齐 256B DataCopy 搬运", "expect_any": ["32B", "256B", "DataCopy"]},
    {"cat": "hardware_compat", "mode": "search", "query": "TPosition UB L1 L0C 存储层次", "expect_any": ["TPosition", "UB", "L1"]},
    {"cat": "hardware_compat", "mode": "search", "query": "Double Buffer TQue SetFlag WaitFlag 同步", "expect_any": ["SetFlag", "WaitFlag", "TQue"]},

    # --- Category 4: Historical experiments & error diagnosis (10) ---
    {"cat": "exp_and_errors", "mode": "errors", "query": "EZ9999", "operator": "PadV3Grad", "expect_any": ["EZ9999", "PadV3Grad"]},
    {"cat": "exp_and_errors", "mode": "errors", "query": "no matching function for call to Muls", "expect_any": ["Muls", "no matching"]},
    {"cat": "exp_and_errors", "mode": "errors", "query": "op_util.h No such file or directory", "expect_any": ["op_util.h", "LayerNormV3", "opbuild"]},
    {"cat": "exp_and_errors", "mode": "errors", "query": "AICore error troubleshooting", "expect_any": ["AICore", "error", "troubleshooting"]},
    {"cat": "exp_and_errors", "mode": "patterns", "query": "tileNum 字段 参数广播", "operator": "LayerNormV3", "expect_any": ["tileNum", "LayerNormV3"]},
    {"cat": "exp_and_errors", "mode": "exp", "operator": "CtcLossV2", "expect_any": ["CtcLossV2", "hist-CtcLossV2"]},
    {"cat": "exp_and_errors", "mode": "exp", "operator": "PadV3Grad", "expect_any": ["PadV3Grad"]},
    {"cat": "exp_and_errors", "mode": "exp", "operator": "StridedSliceGrad", "expect_any": ["StridedSliceGrad"]},
    {"cat": "exp_and_errors", "mode": "exp", "operator": "ConcatD", "expect_any": ["ConcatD"]},
    {"cat": "exp_and_errors", "mode": "exp", "operator": "ConfusionTransposeD", "expect_any": ["ConfusionTransposeD"]},

    # --- Category 5: Bottleneck diagnosis & cross-operator Motif transfer (10) ---
    {"cat": "brief_motif", "mode": "brief", "operator": "PadV3Grad", "actual_us": 42.3, "read_bytes": 16777216, "write_bytes": 16777216, "metrics": {"mte2_ratio": 0.45, "scalar_ratio": 0.52}, "expect_any": ["scalar_overhead", "constexpr", "RULE-SCALAR"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "PadV3Grad", "actual_us": 55.0, "read_bytes": 16777216, "write_bytes": 16777216, "metrics": {"bank_conflict_ratio": 0.35, "vec_ratio": 0.70}, "expect_any": ["bank_conflict", "+256B", "512B"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "LayerNormV3", "dtype": "bf16", "actual_us": 120.0, "read_bytes": 33554432, "write_bytes": 33554432, "metrics": {"vec_ratio": 0.65}, "expect_any": ["BF16", "FP32", "reduction"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "StridedSliceGrad", "actual_us": 85.0, "read_bytes": 16777216, "write_bytes": 16777216, "metrics": {"mte2_ratio": 0.75, "vec_ratio": 0.20}, "expect_any": ["gather_scatter", "memory_bound", "DataCopy"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "ConfusionTransposeD", "actual_us": 90.0, "read_bytes": 33554432, "write_bytes": 33554432, "metrics": {"mte3_ratio": 0.80}, "expect_any": ["transpose", "vnchwconv", "Transpose"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "CustomNewPadOp", "actual_us": 60.0, "read_bytes": 16777216, "write_bytes": 16777216, "metrics": {"mte2_ratio": 0.40, "vec_ratio": 0.40, "pipe_stall_ratio": 0.45}, "expect_any": ["pipeline_bubble", "SetFlag", "WaitFlag"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "CustomGatherOp", "actual_us": 40.0, "read_bytes": 8388608, "write_bytes": 8388608, "metrics": {"core_min_us": 18.0, "core_max_us": 40.0}, "expect_any": ["load_imbalance", "40", "former"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "TinyElemOp", "actual_us": 2.4, "read_bytes": 4096, "write_bytes": 4096, "metrics": {"mte2_ratio": 0.10}, "expect_any": ["launch_overhead", "Tiling", "InitOutput"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "MatmulFused", "compute_unit": "cube", "actual_us": 200.0, "read_bytes": 33554432, "write_bytes": 33554432, "flops": 1.37e11, "metrics": {"mac_ratio": 0.78}, "expect_any": ["cube_compute", "Fixpipe", "235"]},
    {"cat": "brief_motif", "mode": "brief", "operator": "UnknownNewNorm", "actual_us": 50.0, "read_bytes": 16777216, "write_bytes": 16777216, "metrics": {"mte2_ratio": 0.72}, "expect_any": ["reduction", "1,088", "643.4", "DataCopy"]},

    # --- Category 6: HARD Implicit Semantic / Cross-Language / Official Source Retrieval (10) ---
    {"cat": "semantic_official", "mode": "search", "query": "多个计算核写同一个输出地址怎么避免竞态和串行化慢", "expect_any": ["Atomic", "atomic", "Gather", "UB", "PadV3Grad"]},
    {"cat": "semantic_official", "mode": "search", "query": "为什么芯片频率掉了或者测速比理论快了很多", "expect_any": ["Freq", "L2", "96MB", "Cache", "DVFS"]},
    {"cat": "semantic_official", "mode": "search", "query": "片上缓存同时读两条数据流变慢怎么加偏移错开", "expect_any": ["256B", "512B", "Bank", "bank"]},
    {"cat": "semantic_official", "mode": "search", "query": "小尺寸张量核函数本身很快但整体耗时降不下去", "expect_any": ["Launch", "Tiling", "Host", "InitOutput", "1.58"]},
    {"cat": "semantic_official", "mode": "search", "query": "搬运和计算没有并行重叠一直互相等待怎么办", "expect_any": ["Double Buffer", "双缓冲", "SetFlag", "WaitFlag", "流水"]},
    {"cat": "semantic_official", "mode": "code", "query": "RmsNormSingleRow", "expect_any": ["rms_norm", "RmsNorm", "WholeReduce"]},
    {"cat": "semantic_official", "mode": "code", "query": "catlass gemm kernel block", "expect_any": ["catlass", "gemm", "Matmul"]},
    {"cat": "semantic_official", "mode": "search", "query": "mhc expand grouped copy optimization a2", "expect_any": ["mhc", "expand", "official_ops_cases", "grouped"]},
    {"cat": "semantic_official", "mode": "search", "query": "causal conv1d cast once a2 optimization", "expect_any": ["causal", "conv1d", "cast"]},
    {"cat": "semantic_official", "mode": "search", "query": "ResourceConflictRatio aiv_vec_bankgroup_cflt_ratio", "expect_any": ["bankgroup_cflt", "block_stride", "ResourceConflictRatio"]},

    # --- Category 7: Static Microarchitecture Kernel Audit (10) ---
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ pipe.InitBuffer(a, 2, 100000); pipe.InitBuffer(b, 2, 100000); }", "expect_any": ["ub_overflow"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ pipe.InitBuffer(a, 1, 100); }", "expect_any": ["alignment"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ pipe.InitBuffer(a, 1, 4096); pipe.InitBuffer(b, 1, 4096); }", "expect_any": ["bank_conflict"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ for(int i=0;i<n;i++){ PipeBarrier<PIPE_ALL>(); } }", "expect_any": ["pipeline_bubble"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ for(int i=0;i<n;i++){ int x = i / stride; } }", "expect_any": ["scalar_overhead"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ SetFlag<HardEvent::MTE2_V>(0); }", "expect_any": ["sync_bug"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ DataCopyPad(dst, src, extParams, padParams); }", "expect_any": ["DataCopyExtParams"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ Add(c, a, b, 128); }", "dtype": "bf16", "expect_any": ["silicon_dtype_unsupported"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ Transpose(dst, src); }", "dtype": "fp32", "expect_any": ["silicon_dtype_unsupported"]},
    {"cat": "static_audit", "mode": "audit", "code": "void k(){ SetAtomicAdd<float>(); DataCopy(gm, ub, 64); }", "expect_any": ["atomic_bug"]},
]


def _extract_ranked_texts(mode: str, res: dict[str, Any]) -> list[str]:
    if mode == "header":
        return [json.dumps(x, ensure_ascii=False) for x in res.get("declarations", [])]
    if mode == "code":
        return [json.dumps(x, ensure_ascii=False) for x in (res.get("code_graph", []) + res.get("results", []))]
    if mode == "search":
        return [json.dumps(x, ensure_ascii=False) for x in res.get("results", [])]
    if mode == "rules":
        return [json.dumps(x, ensure_ascii=False) for x in res.get("rules", [])]
    if mode == "errors":
        return [json.dumps(x, ensure_ascii=False) for x in (res.get("local_error_signatures", []) + res.get("related_docs", []))]
    if mode == "patterns":
        return [json.dumps(x, ensure_ascii=False) for x in (res.get("curated_cases", []) + res.get("causal_rules", []) + res.get("pattern_docs", []))]
    if mode == "exp":
        return [json.dumps(x, ensure_ascii=False) for x in res.get("experiments", [])]
    if mode == "brief":
        return [json.dumps(res, ensure_ascii=False)]
    if mode == "audit":
        return [json.dumps(res, ensure_ascii=False)]
    return []


def run_eval() -> None:
    cfg = load_config()
    svc = AscendRAGService(cfg)

    by_cat: dict[str, dict[str, Any]] = {}
    total_r5 = total_r10 = 0
    total_rr = 0.0
    latencies_ms: list[float] = []
    failures: list[str] = []

    for idx, case in enumerate(BENCHMARK_CASES, 1):
        cat = case["cat"]
        mode = case["mode"]
        st = by_cat.setdefault(cat, {"n": 0, "r5": 0, "r10": 0, "rr": 0.0})
        st["n"] += 1

        t0 = time.perf_counter()
        if mode == "header":
            res = svc.lookup_cann_header(case["query"], limit=10)
        elif mode == "code":
            res = svc.search_ascend_code(case["query"], operator=case.get("operator"), include_zmd=False, top=8)
        elif mode == "search":
            res = svc.search_cann_docs(case["query"], include_zmd=False, top=10)
        elif mode == "rules":
            res = svc.match_causal_rules(query=case["query"], bottleneck=case.get("bottleneck"), limit=10)
        elif mode == "errors":
            res = svc.search_errors(case["query"], operator=case.get("operator"), top=10)
        elif mode == "patterns":
            res = svc.search_operator_patterns(case["query"], operator=case.get("operator"), top=10)
        elif mode == "exp":
            res = svc.query_experiments(operator=case.get("operator"), limit=10)
        elif mode == "brief":
            res = svc.build_optimization_brief(
                operator=case["operator"],
                dtype=case.get("dtype", "fp16"),
                actual_us=case.get("actual_us"),
                read_bytes=case.get("read_bytes"),
                write_bytes=case.get("write_bytes"),
                flops=case.get("flops"),
                compute_unit=case.get("compute_unit", "vector"),
                msprof_metrics=case.get("metrics"),
            )
        elif mode == "audit":
            res = svc.audit_ascendc_kernel(case["code"], dtype=case.get("dtype", "fp16"))
        else:
            res = {}
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        ranked = _extract_ranked_texts(mode, res)
        expects = [e.lower() for e in case["expect_any"]]
        hit_rank = None
        for r_idx, blob in enumerate(ranked[:10], 1):
            bl = blob.lower()
            if any(e in bl for e in expects):
                hit_rank = r_idx
                break

        if hit_rank is not None:
            if hit_rank <= 5:
                st["r5"] += 1
                total_r5 += 1
            if hit_rank <= 10:
                st["r10"] += 1
                total_r10 += 1
            rr = 1.0 / hit_rank
            st["rr"] += rr
            total_rr += rr
        else:
            failures.append(f"#{idx} [{cat}/{mode}] q={case.get('query') or case.get('operator')} expect={case['expect_any']}")

    n = len(BENCHMARK_CASES)
    latencies_ms.sort()
    summary = {
        "total_queries": n,
        "recall_at_5": round(total_r5 / n, 4),
        "recall_at_10": round(total_r10 / n, 4),
        "mrr": round(total_rr / n, 4),
        "median_latency_ms": round(latencies_ms[n // 2], 2),
        "p90_latency_ms": round(latencies_ms[int(n * 0.9)], 2),
        "by_category": {
            c: {
                "n": v["n"],
                "recall_at_5": round(v["r5"] / v["n"], 4),
                "recall_at_10": round(v["r10"] / v["n"], 4),
                "mrr": round(v["rr"] / v["n"], 4),
            }
            for c, v in by_cat.items()
        },
        "failures": failures,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["recall_at_5"] < 0.90:
        raise SystemExit(f"Recall@5 below 0.90 target: {summary['recall_at_5']}")


if __name__ == "__main__":
    run_eval()
