#!/usr/bin/env python3
"""Unified MCP Server (JSON-RPC 2.0 stdio + shared dispatcher for Streamable HTTP).

Exposes the complete Ascend Operator Intelligence RAG (Local Corpus + ZMD Wiki 30+ KBs
+ Code Graph + Experiment Memory + msprof Roofline) to DSH, Pi, Codex, Claude Code, Cursor, etc.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python3 /path/to/src/ascend_rag/mcp_server.py`
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ascend_rag.service import AscendRAGService, format_as_markdown  # noqa: E402

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "build_optimization_brief",
        "description": (
            "FIRST-PRINCIPLES ENTRY POINT: Pass the current Hardware State Vector (operator, case_name, shape, dtype, "
            "actual_us, read_bytes, write_bytes, flops, msprof_metrics/msprof_path, motif) and receive a compressed, "
            "zero-noise Decision Brief combining: (1) Empirically calibrated 910B4 Size-Aware Roofline T_min & headroom, "
            "(2) Anti-Retrieval Tabu List of failed/rolled-back experiments (DO NOT REPEAT), (3) Cross-operator Motif "
            "Causal Rules, (4) Tier-5 CANN 9.2.1 real header & Ascend910B4.ini guardrails, and (5) Prioritized hypotheses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operator": {"type": "string"},
                "case_name": {"type": "string"},
                "shape": {"type": "string"},
                "dtype": {"type": "string", "default": "fp16"},
                "motif": {"type": "string", "enum": ["elementwise", "reduction", "transpose", "gather_scatter", "pad_window", "matmul_cv", "scan_dp", "general"]},
                "soc": {"type": "string"},
                "cann_version": {"type": "string"},
                "actual_us": {"type": "number"},
                "read_bytes": {"type": "integer"},
                "write_bytes": {"type": "integer"},
                "flops": {"type": "number"},
                "compute_unit": {"type": "string", "enum": ["vector", "cube"], "default": "vector"},
                "cache_mode": {"type": "string", "enum": ["cold_l2", "warm_l2"], "default": "cold_l2"},
                "msprof_metrics": {"type": "object"},
                "msprof_path": {"type": "string"},
                "relevant_apis": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string"},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
            "required": ["operator"],
        },
    },
    {
        "name": "audit_ascendc_kernel",
        "description": (
            "Static pre-compile AscendC microarchitecture auditor powered by Tree-sitter C++ AST & Ascend910B4.ini: "
            "checks 192KB UB memory budget, 32B alignment, 512B Bank-Group conflicts, PipeBarrier<PIPE_ALL> inside loops, "
            "SetFlag/WaitFlag balance, hot-loop runtime div/mod scalar bottlenecks, and 910B4 BF16/Transpose dtype limits."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code_or_path": {"type": "string", "description": "Path to .cpp/.h file OR inline AscendC C++ snippet"},
                "soc": {"type": "string"},
                "dtype": {"type": "string", "default": "fp16"},
                "format": {"type": "string", "enum": ["md", "json"], "default": "json"},
            },
            "required": ["code_or_path"],
        },
    },
    {
        "name": "lookup_cann_header",
        "description": (
            "Tier-5 Executable Ground Truth lookup against REAL CANN 9.2.1 AscendC C++ headers (8,703 __aicore__ APIs, "
            "2,166 structs, 263 enums) and official Ascend910B4.ini intrinsic dtype maps (e.g. DataCopyExtParams, "
            "DataCopyPad, SetFlag, Intrinsic_vadd, Intrinsic_vtranspose)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Exact API/struct/enum/intrinsic name or search text"},
                "kind": {"type": "string", "enum": ["api", "struct", "enum", "intrinsic_dtype"]},
                "limit": {"type": "integer", "default": 10},
                "format": {"type": "string", "enum": ["md", "json"], "default": "json"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "match_causal_rules",
        "description": (
            "Match structured Conditional Causal Rule Cards (Precondition -> Action -> Pitfall -> Expected Effect) "
            "by Algorithmic Motif and Hardware Bottleneck, enabling cross-operator optimization transfer."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operator": {"type": "string"},
                "motif": {"type": "string"},
                "bottleneck": {"type": "string"},
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 8},
                "format": {"type": "string", "enum": ["md", "json"], "default": "json"},
            },
        },
    },
    {
        "name": "search_cann_docs",
        "description": (
            "5-way hybrid search across local Ascend corpus (1,073 docs, hardware baselines, anti-regression guides) "
            "AND ZMD Wiki (30+ Ascend/CANN knowledge bases, 35,156+ cards). Filters & reranks by SoC (910B4/910B3/910C), "
            "CANN version, and evidence quality. Returns handles you can read in full via read_document."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (Chinese/English/API name/concept)"},
                "soc": {"type": "string", "description": "Target SoC, e.g. Ascend910B4, Ascend910B3, Ascend910C"},
                "cann_version": {"type": "string", "description": "Target CANN version, e.g. 9.1.0"},
                "layer": {"type": "string", "description": "Optional local layer filter (A-local, B-official, B2-cann, C-enhanced, D-best-practices, hardware, experiments)"},
                "domain": {"type": "string", "description": "Optional ZMD domain filter (ops, ops-lib, runtime, fusion-patterns, troubleshooting, profiling, stl)"},
                "technology": {"type": "string", "description": "Optional ZMD technology filter (ascendc, triton, catlass, tilelang, apis)"},
                "source": {"type": "string", "description": "Optional ZMD source filter (cannbot, cann-docs, asc-stl, cannbot-skills, recipes, cann-bench, etc.)"},
                "match": {"type": "string", "enum": ["text", "literal"], "description": "Use literal for exact API/symbol names"},
                "deep": {"type": "boolean", "description": "Deep body search on ZMD (requires domain or technology)"},
                "strict_compat": {"type": "boolean", "description": "Hard-filter out incompatible SoC/CANN versions"},
                "include_zmd": {"type": "boolean", "default": True},
                "top": {"type": "integer", "default": 8},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_ascend_code",
        "description": (
            "Search AscendC/C++/Triton operator source code and expand the Code Knowledge Graph "
            "(Host TilingFunc <-> TilingData <-> Kernel <-> AscendC API calls), federated with ZMD asc-stl/ops-lib/cannbot-dsl."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Function, struct, TilingData, kernel pattern, or operator name"},
                "operator": {"type": "string", "description": "Optional operator name filter (e.g. PadV3Grad, ConcatD, LayerNormV3)"},
                "kind": {"type": "string", "enum": ["tiling_func", "tiling_struct", "kernel_class", "kernel_func", "function", "struct"]},
                "include_zmd": {"type": "boolean", "default": True},
                "top": {"type": "integer", "default": 8},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "find_api_usage",
        "description": (
            "Exact lookup for an AscendC/CANN API (e.g. DataCopy, DataCopyPad, SetFlag, GatherMask, ReduceSum, Fixpipe): "
            "returns parameter/alignment constraints, pitfalls, Code Graph callers, ZMD API best practices, and related experiments."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_name": {"type": "string", "description": "Exact AscendC/CANN API name"},
                "soc": {"type": "string"},
                "cann_version": {"type": "string"},
                "operator": {"type": "string"},
                "top": {"type": "integer", "default": 8},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
            "required": ["api_name"],
        },
    },
    {
        "name": "search_operator_patterns",
        "description": (
            "Search structured operator optimization cases and patterns by operator name, category, or bottleneck "
            "(memory_bound, bank_conflict, scalar_overhead, pipeline_bubble, load_imbalance, alignment), with evidence tiers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optimization problem, algorithm, or pattern"},
                "operator": {"type": "string"},
                "bottleneck": {"type": "string"},
                "soc": {"type": "string"},
                "cann_version": {"type": "string"},
                "evidence_min": {"type": "string", "enum": ["tier4", "tier3", "tier2"]},
                "top": {"type": "integer", "default": 8},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_errors",
        "description": (
            "Diagnose compile errors, runtime failures, AICore errors, and EZ/EL/EE error codes across local "
            "error-signatures index + ZMD Wiki troubleshooting knowledge base."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "error_text": {"type": "string", "description": "Error code or message snippet"},
                "operator": {"type": "string"},
                "top": {"type": "integer", "default": 8},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
            "required": ["error_text"],
        },
    },
    {
        "name": "read_document",
        "description": (
            "Read the full Markdown text of any retrieved handle: local corpus path (e.g. A-local/operators/...), "
            "ZMD Wiki card (prefix zmd:<path>, cached locally on read), or experiment record (experiments/<id>)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "handle": {"type": "string", "description": "Document handle from search results"},
                "max_chars": {"type": "integer", "default": 30000},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
            "required": ["handle"],
        },
    },
    {
        "name": "query_experiments",
        "description": (
            "Query structured historical and live optimization experiments (successes, failures, rollbacks, git commits, "
            "per-shape latencies) so the agent never repeats failed attempts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operator": {"type": "string"},
                "status": {"type": "string", "enum": ["success", "failed", "rolled_back", "baseline", "pending", "historical"]},
                "soc": {"type": "string"},
                "cann_version": {"type": "string"},
                "technique": {"type": "string"},
                "query": {"type": "string"},
                "include_shapes": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "default": 15},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
        },
    },
    {
        "name": "record_experiment",
        "description": (
            "Record a new optimization experiment (including FAILED or ROLLED BACK attempts!) with git_commit, "
            "git_diff, hypothesis, modification, per_shape_results, correctness, latency, and failure_reason. "
            "Immediately indexed into FTS5 + Vector memory."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operator": {"type": "string"},
                "hypothesis": {"type": "string"},
                "modification": {"type": "string"},
                "status": {"type": "string", "enum": ["success", "failed", "rolled_back", "baseline", "pending"]},
                "experiment_id": {"type": "string"},
                "git_commit": {"type": "string"},
                "parent_commit": {"type": "string"},
                "git_diff": {"type": "string"},
                "technique": {"type": "array", "items": {"type": "string"}},
                "soc": {"type": "string"},
                "cann_version": {"type": "string"},
                "dtype": {"type": "string"},
                "shape_summary": {"type": "string"},
                "correctness": {"type": "string", "enum": ["pass", "fail", "partial", "unknown"]},
                "baseline_us": {"type": "number"},
                "candidate_us": {"type": "number"},
                "speedup": {"type": "number"},
                "failure_reason": {"type": "string"},
                "bottleneck": {"type": "string"},
                "profiling": {"type": "object"},
                "per_shape_results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "case_name": {"type": "string"},
                            "shape": {"type": "string"},
                            "dtype": {"type": "string"},
                            "baseline_us": {"type": "number"},
                            "candidate_us": {"type": "number"},
                            "roofline_min_us": {"type": "number"},
                            "correctness": {"type": "string"},
                            "bottleneck": {"type": "string"},
                        },
                    },
                },
                "notes": {"type": "string"},
            },
            "required": ["operator", "hypothesis", "modification", "status"],
        },
    },
    {
        "name": "compare_experiments",
        "description": "Compare two experiment IDs or git commits side-by-side across all test cases, highlighting wins and regressions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "exp_a": {"type": "string", "description": "Baseline experiment_id or git_commit"},
                "exp_b": {"type": "string", "description": "Candidate experiment_id or git_commit"},
            },
            "required": ["exp_a", "exp_b"],
        },
    },
    {
        "name": "get_case_leaderboard",
        "description": "Get the Per-Case Champion Leaderboard for an operator (best latency & roofline gap for each of the 50 test cases).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "operator": {"type": "string"},
                "soc": {"type": "string"},
                "limit": {"type": "integer", "default": 60},
            },
            "required": ["operator"],
        },
    },
    {
        "name": "analyze_msprof",
        "description": (
            "Analyze msprof CSV/JSON or pipeline metrics with the 910B4/910B3/910C Roofline Model. "
            "Computes theoretical minimum latency T_min, efficiency %, diagnoses primary/secondary bottlenecks, "
            "and retrieves matching optimization playbooks + historical experiments."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operator": {"type": "string"},
                "case_name": {"type": "string"},
                "soc": {"type": "string"},
                "cann_version": {"type": "string"},
                "actual_us": {"type": "number"},
                "read_bytes": {"type": "integer"},
                "write_bytes": {"type": "integer"},
                "flops": {"type": "number"},
                "compute_unit": {"type": "string", "enum": ["vector", "cube"], "default": "vector"},
                "dtype": {"type": "string", "default": "fp16"},
                "metrics": {
                    "type": "object",
                    "description": "Optional msprof ratios: mte2_ratio, mte3_ratio, vec_ratio, mac_ratio, scalar_ratio, pipe_stall_ratio, bank_conflict_ratio, core_min_us, core_max_us",
                },
                "msprof_path": {"type": "string", "description": "Optional path to msprof CSV/JSON file"},
                "experiment_id": {"type": "string"},
                "format": {"type": "string", "enum": ["md", "json"], "default": "md"},
            },
            "required": ["operator"],
        },
    },
    {
        "name": "run_correctness",
        "description": "Execute configured or explicit operator correctness test command and parse pass/fail summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"type": "string"},
                "timeout_sec": {"type": "integer"},
            },
        },
    },
    {
        "name": "run_benchmark",
        "description": "Execute configured or explicit operator benchmark command and parse per-case latencies (us).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"type": "string"},
                "timeout_sec": {"type": "integer"},
            },
        },
    },
    {
        "name": "index_repository",
        "description": "Incrementally index a local C++/AscendC/Python operator git repository into the Code Knowledge Graph & FTS5 search.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string"},
                "operator_hint": {"type": "string"},
            },
            "required": ["repo_path"],
        },
    },
    {
        "name": "discover_sources",
        "description": "Inspect coverage stats across local corpus, Code Graph, Experiment DB, and ZMD Wiki 30+ federated knowledge bases.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_zmd_remote": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "inspect_kernel_isa",
        "description": (
            "v4.0 SILICON ISA MICROSCOPE: Disassemble compiled AscendC .o/build artifacts (locally or via passwordless `ssh nb` msobjdump) "
            "to inspect per-kernel .text bytes, 16KiB ICache occupancy, stack frame bytes, GPR spills, SET_VECTOR_MASK churn, "
            "SET_FLAG/WAIT_FLAG balance, and optional diff vs baseline .o."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_path": {"type": "string", "description": "Local path, remote path on nb, or 'nb:/abs/path' to .o or build dir"},
                "baseline_path": {"type": "string", "description": "Optional champion .o or build dir for ISA regression diff"},
                "remote_host": {"type": "string", "default": "nb"},
                "disasm_text": {"type": "string", "description": "Optional raw disassembly text for offline parsing"},
                "baseline_disasm_text": {"type": "string"},
                "format": {"type": "string", "enum": ["md", "json"], "default": "json"},
            },
        },
    },
    {
        "name": "rank_compass_headroom",
        "description": (
            "v4.0 EXACT SCORING-GRADIENT HIT-LIST: Ingest fiftyevaluation `judge_npu.py --opt-compass --calibrate-floor` JSON "
            "(local or 'nb:/path') and compute exact platform score gradient dScore/d(-t_i), recoverable points, Pass B cold-ICache "
            "and Pass C cold-L2 HBM bottlenecks, Niche clustering, and saturated cases NOT to waste turns on."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "compass_json_or_path": {"type": "string", "description": "Path (local or 'nb:/path') or raw JSON from judge_npu.py --opt-compass"},
                "tbest_json_or_path": {"type": "string", "description": "Optional 50-element tbest_roofline.json override"},
                "remote_host": {"type": "string", "default": "nb"},
                "top_k": {"type": "integer", "default": 12},
                "format": {"type": "string", "enum": ["md", "json"], "default": "json"},
            },
            "required": ["compass_json_or_path"],
        },
    },
    {
        "name": "solve_ub_schedule",
        "description": (
            "v4.0 NEURO-SYMBOLIC DETERMINISTIC SOLVER: Exact 192KB UB 2D lifetime-interval packing + 512B Bank-Group (+256B) "
            "conflict-free congruence + hardware EVENT_ID (0..7) allocator for Ascend 910B4. Outputs verified AscendC constexpr UB offsets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "buffers": {
                    "type": "array",
                    "description": "List of {name, size_bytes, slots?, live_start?, live_end?, conflict_with?, pipe_producer?, pipe_consumer?}",
                    "items": {"type": "object"},
                },
                "ub_limit_bytes": {"type": "integer", "default": 196608},
                "bank_group_cycle": {"type": "integer", "default": 512},
                "bank_safe_offset": {"type": "integer", "default": 256},
                "align_bytes": {"type": "integer", "default": 32},
                "max_event_ids": {"type": "integer", "default": 8},
                "format": {"type": "string", "enum": ["md", "json"], "default": "json"},
            },
            "required": ["buffers"],
        },
    },
]


def call_tool(svc: AscendRAGService, name: str, args: dict[str, Any]) -> str:
    fmt = args.pop("format", "md")

    if name == "build_optimization_brief":
        data = svc.build_optimization_brief(**args)
    elif name == "audit_ascendc_kernel":
        data = svc.audit_ascendc_kernel(**args)
    elif name == "lookup_cann_header":
        data = svc.lookup_cann_header(**args)
    elif name == "match_causal_rules":
        data = svc.match_causal_rules(**args)
    elif name == "search_cann_docs":
        data = svc.search_cann_docs(**args)
    elif name == "search_ascend_code":
        data = svc.search_ascend_code(**args)
    elif name == "find_api_usage":
        data = svc.find_api_usage(**args)
    elif name == "search_operator_patterns":
        data = svc.search_operator_patterns(**args)
    elif name == "search_errors":
        data = svc.search_errors(**args)
    elif name == "read_document":
        data = svc.read_document(**args)
    elif name == "query_experiments":
        data = svc.query_experiments(**args)
    elif name == "record_experiment":
        data = svc.record_experiment(**args)
    elif name == "compare_experiments":
        data = svc.compare_experiments(**args)
    elif name == "get_case_leaderboard":
        data = svc.get_case_leaderboard(**args)
    elif name == "analyze_msprof":
        data = svc.analyze_msprof(**args)
    elif name == "run_correctness":
        data = svc.run_correctness(**args)
    elif name == "run_benchmark":
        data = svc.run_benchmark(**args)
    elif name == "index_repository":
        data = svc.index_repo(**args)
    elif name == "discover_sources":
        data = svc.discover_sources(**args)
    elif name == "inspect_kernel_isa":
        data = svc.inspect_kernel_isa(**args)
    elif name == "rank_compass_headroom":
        data = svc.rank_compass_headroom(**args)
    elif name == "solve_ub_schedule":
        data = svc.solve_ub_schedule(**args)
    else:
        return json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)

    if fmt == "json":
        return json.dumps(data, ensure_ascii=False, indent=2)
    return format_as_markdown(data)


# First-Principles Minimal-Noise Tool Profile (10 surgical v4.0 tools for optimal Flash/Gemini/Claude accuracy)
EXTREME_TOOL_NAMES = {
    "build_optimization_brief",
    "audit_ascendc_kernel",
    "lookup_cann_header",
    "inspect_kernel_isa",
    "rank_compass_headroom",
    "solve_ub_schedule",
    "search_cann_docs",
    "read_document",
    "record_experiment",
    "compare_experiments",
}


def get_tools(profile: str = "full") -> list[dict[str, Any]]:
    if profile == "extreme":
        return [t for t in MCP_TOOLS if t["name"] in EXTREME_TOOL_NAMES]
    return MCP_TOOLS


def dispatch_jsonrpc(svc: AscendRAGService, msg: dict[str, Any], *, profile: str = "full") -> dict[str, Any] | None:
    method = msg.get("method", "")
    msg_id = msg.get("id")

    if method == "initialize":
        proto = (msg.get("params") or {}).get("protocolVersion") or "2024-11-05"
        result = {
            "protocolVersion": proto,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": f"ascend-operator-rag-{profile}", "version": "4.0.0"},
        }
    elif method in {"notifications/initialized", "initialized"}:
        return None
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": get_tools(profile)}
    elif method == "tools/call":
        params = msg.get("params") or {}
        tname = params.get("name", "")
        targs = dict(params.get("arguments") or {})
        try:
            text = call_tool(svc, tname, targs)
            result = {"content": [{"type": "text", "text": text}]}
        except Exception as exc:
            result = {"content": [{"type": "text", "text": f"Error executing {tname}: {exc}"}], "isError": True}
    else:
        if msg_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    if msg_id is None:
        return None
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def main() -> None:
    profile = os.environ.get("ASCEND_RAG_MCP_PROFILE", "full")
    for idx, arg in enumerate(sys.argv[1:]):
        if arg == "--profile" and idx + 2 < len(sys.argv):
            profile = sys.argv[idx + 2]
        elif arg.startswith("--profile="):
            profile = arg.split("=", 1)[1]

    svc = AscendRAGService()
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        line = stdin.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        # Support both Content-Length framed and newline-delimited JSON-RPC
        framed = False
        if stripped.lower().startswith(b"content-length:"):
            framed = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            raw_body = stdin.read(length)
        else:
            raw_body = stripped

        try:
            msg = json.loads(raw_body.decode("utf-8"))
        except Exception:
            continue

        resp = dispatch_jsonrpc(svc, msg, profile=profile)
        if resp is None:
            continue
        payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
        if framed:
            stdout.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
        else:
            stdout.write(payload + b"\n")
        stdout.flush()


if __name__ == "__main__":
    main()
