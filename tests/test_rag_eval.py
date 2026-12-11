#!/usr/bin/env python3
"""End-to-end verification & RAG evaluation suite for Ascend Operator Intelligence RAG."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import requests

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from ascend_rag.config import load_config  # noqa: E402
from ascend_rag.db import get_connection  # noqa: E402
from ascend_rag.http_server import make_handler  # noqa: E402
from ascend_rag.service import AscendRAGService  # noqa: E402


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")
    print(f"  [PASS] {msg}")


def run_all_tests() -> None:
    cfg = load_config()
    svc = AscendRAGService(cfg)

    print("1. Testing discover_sources (Local + ZMD Wiki 30+ KBs)...")
    disc = svc.discover_sources(include_zmd_remote=True)
    li = disc["local_index"]
    zf = disc["zmd_wiki_federation"]
    assert_true(li["document_chunks"] > 1000, f"Local chunks indexed: {li['document_chunks']}")
    assert_true(li["curated_cases"] >= 19, f"Curated cases indexed: {li['curated_cases']}")
    assert_true(li["error_signatures"] >= 150, f"Error signatures indexed: {li['error_signatures']}")
    assert_true(li["experiments"] >= 5, f"Historical experiments imported: {li['experiments']} ({li['experiment_shape_records']} shape rows)")
    assert_true(li["code_symbols"] >= 50, f"Code Graph symbols extracted: {li['code_symbols']} ({li['code_edges']} edges)")
    assert_true(li["tier5_cann_header_truth"] >= 5000, f"Tier-5 CANN 9.2.1 header truth entries: {li['tier5_cann_header_truth']}")
    assert_true(li["causal_rule_cards"] >= 20, f"Causal Rule Cards loaded: {li['causal_rule_cards']}")
    assert_true(li["empirical_910b4_calibrated"] is True, "Empirical 910B4 calibration JSON active")
    assert_true((zf.get("total_cards") or 0) > 30000, f"ZMD Wiki federated live cards: {zf.get('total_cards')}")

    print("\n2. Testing 5-way Hybrid Search + Hardware/CANN Compat Reranking...")
    res = svc.search_cann_docs("DataCopyPad stride gap 对齐", soc="Ascend910B4", cann_version="9.1.0", top=8)
    origins = {r["origin"] for r in res["results"]}
    assert_true(len(res["results"]) >= 5, f"Hybrid search returned {len(res['results'])} results (origins={origins})")
    assert_true("local" in origins or "hardware" in origins, "Local corpus results included")
    assert_true("zmd" in origins, "ZMD Wiki federated results included")

    print("\n3. Testing Exact API Lookup (find_api_usage)...")
    api_res = svc.find_api_usage("DataCopy", soc="Ascend910B4", cann_version="9.1.0")
    assert_true(len(api_res["docs_and_guides"]) >= 4, f"API guides returned: {len(api_res['docs_and_guides'])}")
    assert_true(len(api_res["code_graph_callers"]) >= 1, f"Code Graph callers of DataCopy: {len(api_res['code_graph_callers'])}")

    print("\n4. Testing Code Knowledge Graph Search...")
    code_res = svc.search_ascend_code("TilingData", operator="PadV3Grad")
    assert_true(len(code_res["code_graph"]) >= 1, f"Code Graph returned {len(code_res['code_graph'])} symbols")

    print("\n5. Testing Operator Patterns & Error Diagnosis...")
    pat_res = svc.search_operator_patterns("bank conflict", operator="PadV3Grad", bottleneck="bank_conflict")
    assert_true(len(pat_res["pattern_docs"]) >= 2, f"Pattern docs found: {len(pat_res['pattern_docs'])}")
    err_res = svc.search_errors("EZ9999", operator="PadV3Grad")
    assert_true(len(err_res["local_error_signatures"]) >= 1, f"Error signatures matched: {len(err_res['local_error_signatures'])}")

    print("\n6. Testing Unified read_document + ZMD Read-Through Cache...")
    zmd_handle = next((r["handle"] for r in res["results"] if r["handle"].startswith("zmd:")), None)
    assert_true(zmd_handle is not None, f"Found ZMD handle to read: {zmd_handle}")
    doc1 = svc.read_document(zmd_handle)
    assert_true(len(doc1.get("content", "")) > 100, f"Read ZMD card body ({len(doc1.get('content', ''))} chars)")
    doc2 = svc.read_document(zmd_handle)
    assert_true(doc2.get("cached") is True, "Second read served instantaneously from local SQLite cache")

    print("\n7. Testing Experiment Memory Closed Loop (record -> query -> compare -> leaderboard)...")
    r1 = svc.record_experiment(
        experiment_id="EXP-TEST-BASE",
        operator="PadV3Grad",
        hypothesis="Baseline 910B4 measurement",
        modification="baseline unspecialized",
        status="baseline",
        git_commit="test-base-001",
        soc="Ascend910B4",
        cann_version="9.1.0",
        correctness="pass",
        per_shape_results=[
            {"case_name": "case_01", "shape": "1x16x18x3840", "dtype": "fp16", "baseline_us": 42.0, "candidate_us": 42.0, "roofline_min_us": 18.0},
            {"case_name": "case_02", "shape": "1x32x64x128", "dtype": "fp16", "baseline_us": 12.5, "candidate_us": 12.5, "roofline_min_us": 4.2},
        ],
    )
    r2 = svc.record_experiment(
        experiment_id="EXP-TEST-OPT",
        operator="PadV3Grad",
        hypothesis="Compile-time template specialization + UB bank padding eliminates scalar & bank stalls",
        modification="Specialized case_01/02 templates + 32B padding",
        status="success",
        git_commit="test-opt-002",
        parent_commit="test-base-001",
        technique=["template_specialization", "bank_conflict_padding"],
        soc="Ascend910B4",
        cann_version="9.1.0",
        correctness="pass",
        per_shape_results=[
            {"case_name": "case_01", "shape": "1x16x18x3840", "dtype": "fp16", "baseline_us": 42.0, "candidate_us": 24.0, "roofline_min_us": 18.0},
            {"case_name": "case_02", "shape": "1x32x64x128", "dtype": "fp16", "baseline_us": 12.5, "candidate_us": 6.1, "roofline_min_us": 4.2},
        ],
    )
    assert_true(r2["speedup"] and r2["speedup"] > 1.5, f"Recorded experiment speedup={r2['speedup']}x")
    cmp_res = svc.compare_experiments("EXP-TEST-BASE", "EXP-TEST-OPT")
    assert_true(cmp_res["summary"]["improved"] == 2, f"Compare detected {cmp_res['summary']['improved']}/2 improved shapes")
    lb = svc.get_case_leaderboard("PadV3Grad", soc="Ascend910B4")
    assert_true(lb["total_cases"] >= 2, f"Leaderboard tracks {lb['total_cases']} cases")

    # Clean up synthetic test records so DB stays spotless
    conn = get_connection(cfg.db_path)
    try:
        conn.execute("DELETE FROM experiments WHERE experiment_id IN ('EXP-TEST-BASE', 'EXP-TEST-OPT')")
        conn.execute("DELETE FROM documents WHERE doc_key IN ('exp:EXP-TEST-BASE', 'exp:EXP-TEST-OPT')")
        conn.commit()
    finally:
        conn.close()

    print("\n8. Testing msprof + 910B4 Roofline Analyzer...")
    prof = svc.analyze_msprof(
        operator="PadV3Grad",
        case_name="case_17",
        soc="Ascend910B4",
        actual_us=42.3,
        read_bytes=16 * 1024 * 1024,
        write_bytes=16 * 1024 * 1024,
        metrics={"mte2_ratio": 0.72, "vec_ratio": 0.25, "scalar_ratio": 0.45},
        save_report=False,
    )
    assert_true(prof["roofline"]["roofline_min_us"] is not None, f"910B4 Roofline T_min={prof['roofline']['roofline_min_us']}us, eff={prof['roofline']['roofline_efficiency_pct']}%")
    assert_true(prof["diagnosis"]["primary_bottleneck"] in {"scalar_overhead", "memory_bound", "pipeline_bubble"}, f"Diagnosed bottleneck: {prof['diagnosis']['primary_bottleneck']}")
    assert_true(len(prof.get("rag_evidence", [])) >= 1, f"Attached {len(prof['rag_evidence'])} RAG playbooks")

    # Test real CANN 9.2.1 8-CSV msprof op directory fixture captured from live 910B4!
    real_msprof_dir = Path(__file__).resolve().parent / "fixtures" / "msprof_910b4_cann921"
    if real_msprof_dir.is_dir():
        real_prof = svc.analyze_msprof(
            operator="Add",
            case_name="live_910b4_add_48mb",
            msprof_path=str(real_msprof_dir),
            read_bytes=32 * 1024 * 1024,
            write_bytes=16 * 1024 * 1024,
            save_report=False,
            attach_rag_evidence=False,
        )
        assert_true(real_prof["diagnosis"]["primary_bottleneck"] == "memory_bound", f"Real CANN 9.2.1 8-CSV msprof Add diagnosed as pure memory_bound (mte2={real_prof['pipeline_metrics']['mte2_ratio']})")
        assert_true(real_prof["roofline"]["actual_us"] == 46.1, f"Real msprof Task Duration parsed accurately: {real_prof['roofline']['actual_us']}us")

    print("\n9. Testing MCP stdio JSON-RPC 2.0 Protocol...")
    mcp_script = Path(__file__).resolve().parents[1] / "src" / "ascend_rag" / "mcp_server.py"
    reqs = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "discover_sources", "arguments": {"include_zmd_remote": False}}}),
    ]) + "\n"
    proc = subprocess.run(["python3", str(mcp_script)], input=reqs, text=True, capture_output=True, timeout=30)
    assert_true(proc.returncode == 0, f"MCP stdio exited cleanly (rc={proc.returncode})")
    lines = [json.loads(l) for l in proc.stdout.strip().splitlines() if l.strip()]
    assert_true(len(lines) == 3, f"Received 3 JSON-RPC responses")
    assert_true(len(lines[1]["result"]["tools"]) == 22, f"Exposed {len(lines[1]['result']['tools'])} MCP tools (full)")

    print("\n10. Testing HTTP REST API + OpenAPI 3.1 + Streamable HTTP MCP (/mcp) + /api/brief + /api/audit...")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc, "127.0.0.1", 0))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        r_health = requests.get(f"http://127.0.0.1:{port}/health", timeout=5).json()
        assert_true(r_health["status"] == "ok", "GET /health OK")
        r_oa = requests.get(f"http://127.0.0.1:{port}/openapi.json", timeout=5).json()
        assert_true(r_oa["openapi"] == "3.1.0", "GET /openapi.json valid OpenAPI 3.1")
        r_hdr = requests.get(f"http://127.0.0.1:{port}/api/header", params={"q": "DataCopyExtParams"}, timeout=5).json()
        assert_true(r_hdr["count"] >= 1, f"GET /api/header DataCopyExtParams OK ({r_hdr['count']} hits)")
        r_aud = requests.post(
            f"http://127.0.0.1:{port}/api/audit",
            json={
                "code_or_path": (
                    "__aicore__ void BadKernel() {\n"
                    "  pipe.InitBuffer(qA, 2, 65536);\n"
                    "  pipe.InitBuffer(qB, 2, 65536);\n"
                    "  for (int i = 0; i < n; ++i) {\n"
                    "    int idx = i / stride;\n"
                    "    Add(c, a, b, 128);\n"
                    "    PipeBarrier<PIPE_ALL>();\n"
                    "  }\n"
                    "  SetFlag<HardEvent::MTE2_V>(0);\n"
                    "}"
                ),
                "dtype": "bf16",
            },
            timeout=10,
        ).json()
        cats = {f["category"] for f in r_aud["findings"]}
        assert_true(
            {"ub_overflow", "pipeline_bubble", "sync_bug", "silicon_dtype_unsupported"}.issubset(cats),
            f"POST /api/audit caught all static microarchitecture bugs ({r_aud['ast_engine']}, cats={sorted(cats)})",
        )
        r_brief = requests.post(
            f"http://127.0.0.1:{port}/api/brief?format=md",
            json={
                "operator": "PadV3Grad",
                "case_name": "case_17",
                "shape": "1x16x18x3840",
                "dtype": "fp16",
                "actual_us": 65.0,
                "read_bytes": 16777216,
                "write_bytes": 16777216,
                "msprof_metrics": {"bank_conflict_ratio": 0.35, "scalar_ratio": 0.45},
            },
            timeout=15,
        )
        assert_true(r_brief.status_code == 200 and "Optimization Decision Brief" in r_brief.text and "+256B" in r_brief.text, "POST /api/brief?format=md synthesized Zero-Noise Brief with 910B4 bank rule")
        r_s = requests.get(f"http://127.0.0.1:{port}/api/search", params={"q": "Ascend910B4 UB", "zmd": "0", "format": "md"}, timeout=10)
        assert_true(r_s.status_code == 200 and "Ascend910B4" in r_s.text, "GET /api/search?format=md OK")
        r_mcp = requests.post(
            f"http://127.0.0.1:{port}/mcp",
            json={"jsonrpc": "2.0", "id": 99, "method": "tools/list"},
            timeout=5,
        ).json()
        assert_true(len(r_mcp["result"]["tools"]) == 22, "POST /mcp Streamable HTTP MCP OK (22 tools)")
    finally:
        server.shutdown()
        server.server_close()

    print("\n11. Testing v4.0 Neuro-Symbolic Silicon Engines (ISA Microscope, Compass Headroom, UB+Bank Solver)...")
    sample_disasm_base = """
0000000000000000 <ConfusionTransposeD_schMode_0>:
   0: 01 00 00 00  COPY_GM_TO_UB r0, r1
   4: 02 00 00 00  SET_FLAG MTE2, MTE3, 0
   8: 03 00 00 00  WAIT_FLAG MTE2, MTE3, 0
   c: 04 00 00 00  COPY_UB_TO_GM r2, r0
"""
    sample_disasm_bad = """
0000000000000000 <ConfusionTransposeD_schMode_0>:
   0: 01 00 00 00  SUB SP, SP, #1936
   4: 02 00 00 00  ST [SP, #16], r3
   8: 03 00 00 00  SET_VECTOR_MASK 0, 256
   c: 04 00 00 00  PIPE_BARRIER ALL
  10: 05 00 00 00  COPY_UB_TO_GM r2, r0
"""
    isa_rep = svc.inspect_kernel_isa(disasm_text=sample_disasm_bad, baseline_disasm_text=sample_disasm_base)
    assert_true(
        isa_rep["symbols"][0]["stack_frame_bytes"] == 1936 and isa_rep["symbols"][0]["pipe_barrier_all_ops"] == 1,
        f"inspect_kernel_isa caught 1936B stack frame & PIPE_BARRIER<ALL> (alerts={len(isa_rep['alerts'])})",
    )
    assert_true(
        any("REGRESSION" in a for a in isa_rep["alerts"]),
        "inspect_kernel_isa flagged stack/text regression vs baseline",
    )

    sample_compass = json.dumps({
        "status": "Pass",
        "score": 82.5,
        "pass_count": 3,
        "result_list": [
            {"testcase_id": 0, "visible": True, "testcase_status": "Pass", "time": 3.30, "best_time": 3.28},
            {"testcase_id": 1, "visible": True, "testcase_status": "Pass", "time": 5.50, "best_time": 3.28},
            {"testcase_id": 31, "visible": False, "testcase_status": "Pass", "time": 18.0, "best_time": 10.99},
        ],
        "opt_compass": {
            "cold_icache_probe": {"1": {"warm_us": 5.5, "cold_icache_us": 6.4, "cold_delta_us": 0.9, "cold_icm": 0.42, "block_num": 4}},
            "cold_l2_hbm_probe": {"31": {"warm_us": 18.0, "l2cold_us": 24.0, "hbm_gbps": 520.0, "roofline_pct": 47.8, "bytes": 4194304, "block_num": 40}},
            "warnings": [],
        },
    })
    hr = svc.rank_compass_headroom(sample_compass)
    assert_true(hr["saturated_case_ids"] == [0], f"rank_compass_headroom identified saturated case 0 ({hr['saturated_case_ids']})")
    assert_true(hr["top_targets"][0]["case_id"] in {1, 31} and hr["top_targets"][0]["pts_per_us_saved"] > 0, f"rank_compass_headroom computed exact gradient top target={hr['top_targets'][0]['case_id']}")

    ub_sol = svc.solve_ub_schedule([
        {"name": "srcA", "size_bytes": 16384, "slots": 2, "live_start": 0, "live_end": 2, "conflict_with": ["srcB"], "pipe_producer": "MTE2", "pipe_consumer": "V"},
        {"name": "srcB", "size_bytes": 16384, "slots": 2, "live_start": 0, "live_end": 2, "conflict_with": ["srcA"], "pipe_producer": "MTE2", "pipe_consumer": "V"},
        {"name": "dst", "size_bytes": 16384, "slots": 2, "live_start": 1, "live_end": 3, "pipe_producer": "V", "pipe_consumer": "MTE3"},
    ])
    assert_true(ub_sol["feasible"] and ub_sol["peak_ub_bytes"] <= 196608, f"solve_ub_schedule packed cleanly: peak={ub_sol['peak_ub_bytes']:,}B ({ub_sol['ub_utilization_pct']}%)")
    assert_true(ub_sol["bank_group_certificate"][0]["conflict_free"], f"solve_ub_schedule proved +256B mod512 bank-conflict-free: {ub_sol['bank_group_certificate']}")

    print("\nALL 11 END-TO-END VERIFICATION SUITES PASSED!")


if __name__ == "__main__":
    run_all_tests()
