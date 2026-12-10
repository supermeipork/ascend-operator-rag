#!/usr/bin/env python3
"""CLI for Unified Ascend Operator Intelligence RAG — designed for fast shell invocation by DSH, Pi, Codex, Claude, and humans."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ascend_rag.config import load_config  # noqa: E402
from ascend_rag.http_server import run_server  # noqa: E402
from ascend_rag.mcp_server import main as run_mcp_stdio  # noqa: E402
from ascend_rag.service import AscendRAGService, format_as_markdown  # noqa: E402


def _emit(data: Any, fmt: str) -> None:
    if fmt == "json":
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(format_as_markdown(data))


def build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", default=argparse.SUPPRESS, help="Path to config.yaml")
    shared.add_argument("--format", choices=["md", "json"], default=argparse.SUPPRESS, help="Output format (md or json)")

    p = argparse.ArgumentParser(prog="ascend-rag", description="Unified Ascend Operator Intelligence RAG CLI")
    p.add_argument("--config", default=None, help="Path to config.yaml")
    p.add_argument("--format", choices=["md", "json"], default="md", help="Output format (default: md for minimal tokens)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # brief (Hardware State Vector -> Zero-Noise Decision Brief)
    sp = sub.add_parser("brief", parents=[shared], help="Synthesize Zero-Noise Optimization Decision Brief from Hardware State Vector")
    sp.add_argument("--operator", required=True)
    sp.add_argument("--case-name", default="")
    sp.add_argument("--shape", default="")
    sp.add_argument("--dtype", default="fp16")
    sp.add_argument("--motif")
    sp.add_argument("--soc")
    sp.add_argument("--cann")
    sp.add_argument("--actual-us", type=float)
    sp.add_argument("--read-bytes", type=int)
    sp.add_argument("--write-bytes", type=int)
    sp.add_argument("--flops", type=float)
    sp.add_argument("--compute-unit", choices=["vector", "cube"], default="vector")
    sp.add_argument("--cache-mode", choices=["cold_l2", "warm_l2"], default="cold_l2")
    sp.add_argument("--msprof-path")
    sp.add_argument("--metrics-json")
    sp.add_argument("--apis", help="Comma-separated relevant API names")
    sp.add_argument("--notes", default="")

    # audit (Tree-sitter AST + 192KB UB + 512B Bank + 910B4 Dtype static kernel auditor)
    sp = sub.add_parser("audit", parents=[shared], help="Static pre-compile Tree-sitter AST & 910B4 UB/Bank/Sync/Dtype AscendC kernel auditor")
    sp.add_argument("code_or_path", help="Path to AscendC .cpp/.h file or inline snippet")
    sp.add_argument("--soc")
    sp.add_argument("--dtype", default="fp16")

    # header (Tier-5 CANN 9.2.1 header & Ascend910B4.ini truth)
    sp = sub.add_parser("header", parents=[shared], help="Lookup Tier-5 CANN 9.2.1 C++ header declarations & Ascend910B4.ini intrinsic dtypes")
    sp.add_argument("query")
    sp.add_argument("--kind", choices=["api", "struct", "enum", "intrinsic_dtype"])
    sp.add_argument("--limit", type=int, default=10)

    # rules (Conditional Causal Rule Cards)
    sp = sub.add_parser("rules", parents=[shared], help="Match Conditional Causal Rule Cards by Motif & Bottleneck")
    sp.add_argument("query", nargs="?", default="")
    sp.add_argument("--operator", default="")
    sp.add_argument("--motif")
    sp.add_argument("--bottleneck")
    sp.add_argument("--limit", type=int, default=8)

    # ingest
    sp = sub.add_parser("ingest", parents=[shared], help="Ingest local Ascend corpus, benchmarks, cases, errors & build Code Graph + Vectors")
    sp.add_argument("--rebuild", action="store_true", help="Rebuild local tables before ingesting")

    # discover
    sp = sub.add_parser("discover", parents=[shared], help="Inspect coverage across local corpus & ZMD Wiki 30+ KBs")
    sp.add_argument("--offline", action="store_true")

    # search
    sp = sub.add_parser("search", parents=[shared], help="5-way hybrid search across local corpus + ZMD Wiki 30+ KBs")
    sp.add_argument("query")
    sp.add_argument("--top", type=int, default=8)
    sp.add_argument("--soc")
    sp.add_argument("--cann")
    sp.add_argument("--layer")
    sp.add_argument("--domain")
    sp.add_argument("--technology")
    sp.add_argument("--source")
    sp.add_argument("--match", choices=["text", "literal"], default="text")
    sp.add_argument("--deep", action="store_true")
    sp.add_argument("--strict-compat", action="store_true")
    sp.add_argument("--no-zmd", action="store_true")

    # code
    sp = sub.add_parser("code", parents=[shared], help="Search AscendC/C++/Triton code + Code Knowledge Graph dependencies")
    sp.add_argument("query")
    sp.add_argument("--operator")
    sp.add_argument("--kind")
    sp.add_argument("--top", type=int, default=8)
    sp.add_argument("--no-zmd", action="store_true")

    # api
    sp = sub.add_parser("api", parents=[shared], help="Exact AscendC/CANN API constraints, pitfalls, callers & experiments")
    sp.add_argument("api_name")
    sp.add_argument("--soc")
    sp.add_argument("--cann")
    sp.add_argument("--operator")
    sp.add_argument("--top", type=int, default=8)

    # patterns
    sp = sub.add_parser("patterns", parents=[shared], help="Search operator optimization patterns & curated cases")
    sp.add_argument("query", nargs="?", default="")
    sp.add_argument("--operator")
    sp.add_argument("--bottleneck")
    sp.add_argument("--soc")
    sp.add_argument("--cann")
    sp.add_argument("--evidence-min", choices=["tier4", "tier3", "tier2"])
    sp.add_argument("--top", type=int, default=8)

    # errors
    sp = sub.add_parser("errors", parents=[shared], help="Diagnose compile/runtime/EZ/AICore error signatures")
    sp.add_argument("error_text")
    sp.add_argument("--operator")
    sp.add_argument("--top", type=int, default=8)

    # read
    sp = sub.add_parser("read", parents=[shared], help="Read full local doc, zmd:<path> card, or experiment")
    sp.add_argument("handle")
    sp.add_argument("--max-chars", type=int, default=30000)

    # experiments
    sp = sub.add_parser("exp-query", parents=[shared], help="Query past optimization experiments")
    sp.add_argument("--operator")
    sp.add_argument("--status")
    sp.add_argument("--soc")
    sp.add_argument("--cann")
    sp.add_argument("--technique")
    sp.add_argument("--q")
    sp.add_argument("--shapes", action="store_true")
    sp.add_argument("--limit", type=int, default=15)

    sp = sub.add_parser("exp-record", parents=[shared], help="Record an experiment (pass JSON file or flags)")
    sp.add_argument("--json-file", help="Path to JSON payload for record_experiment")
    sp.add_argument("--operator")
    sp.add_argument("--hypothesis")
    sp.add_argument("--modification")
    sp.add_argument("--status", default="recorded")
    sp.add_argument("--git-commit", default="")
    sp.add_argument("--parent-commit", default="")
    sp.add_argument("--soc")
    sp.add_argument("--cann")
    sp.add_argument("--correctness", default="unknown")
    sp.add_argument("--baseline-us", type=float)
    sp.add_argument("--candidate-us", type=float)
    sp.add_argument("--failure-reason", default="")
    sp.add_argument("--bottleneck", default="")
    sp.add_argument("--notes", default="")

    sp = sub.add_parser("exp-compare", parents=[shared], help="Compare two experiments or commits per shape")
    sp.add_argument("exp_a")
    sp.add_argument("exp_b")

    sp = sub.add_parser("leaderboard", parents=[shared], help="Show Per-Case Champion Leaderboard for an operator")
    sp.add_argument("operator")
    sp.add_argument("--soc")
    sp.add_argument("--limit", type=int, default=60)

    # msprof
    sp = sub.add_parser("msprof", parents=[shared], help="Analyze msprof metrics/file with 910B4 Roofline model")
    sp.add_argument("--operator", required=True)
    sp.add_argument("--case-name", default="")
    sp.add_argument("--soc")
    sp.add_argument("--cann")
    sp.add_argument("--actual-us", type=float)
    sp.add_argument("--read-bytes", type=int)
    sp.add_argument("--write-bytes", type=int)
    sp.add_argument("--flops", type=float)
    sp.add_argument("--compute-unit", choices=["vector", "cube"], default="vector")
    sp.add_argument("--dtype", default="fp16")
    sp.add_argument("--msprof-path")
    sp.add_argument("--metrics-json", help="Inline JSON dict of msprof ratios")

    # index-repo
    sp = sub.add_parser("index-repo", parents=[shared], help="Index a local C++/AscendC/Python git repository into Code Graph")
    sp.add_argument("repo_path")
    sp.add_argument("--operator", default="")

    # sync-zmd
    sp = sub.add_parser("sync-zmd", parents=[shared], help="Pull a batch of ZMD Wiki cards into local SQLite + FTS5 cache")
    sp.add_argument("--source")
    sp.add_argument("--domain")
    sp.add_argument("--technology")
    sp.add_argument("--q", default="")
    sp.add_argument("--limit", type=int, default=30)

    # mcp & serve
    sub.add_parser("mcp", parents=[shared], help="Run MCP server over stdio (for DSH/Codex/Claude/Cursor)")
    sp = sub.add_parser("serve", parents=[shared], help="Run HTTP REST + OpenAPI 3.1 + Streamable HTTP MCP (/mcp) server")
    sp.add_argument("--host")
    sp.add_argument("--port", type=int)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "mcp":
        run_mcp_stdio()
        return 0

    cfg = load_config(args.config)
    if args.cmd == "serve":
        run_server(cfg, host=args.host, port=args.port)
        return 0

    svc = AscendRAGService(cfg)
    fmt = args.format

    if args.cmd == "brief":
        metrics = json.loads(args.metrics_json) if args.metrics_json else None
        apis = [x.strip() for x in args.apis.split(",") if x.strip()] if args.apis else None
        _emit(
            svc.build_optimization_brief(
                operator=args.operator,
                case_name=args.case_name,
                shape=args.shape,
                dtype=args.dtype,
                motif=args.motif,
                soc=args.soc,
                cann_version=args.cann,
                actual_us=args.actual_us,
                read_bytes=args.read_bytes,
                write_bytes=args.write_bytes,
                flops=args.flops,
                compute_unit=args.compute_unit,
                cache_mode=args.cache_mode,
                msprof_metrics=metrics,
                msprof_path=args.msprof_path,
                relevant_apis=apis,
                notes=args.notes,
            ),
            fmt,
        )
    elif args.cmd == "audit":
        _emit(svc.audit_ascendc_kernel(args.code_or_path, soc=args.soc, dtype=args.dtype), fmt)
    elif args.cmd == "header":
        _emit(svc.lookup_cann_header(args.query, kind=args.kind, limit=args.limit), fmt)
    elif args.cmd == "rules":
        _emit(svc.match_causal_rules(operator=args.operator, motif=args.motif, bottleneck=args.bottleneck, query=args.query, limit=args.limit), fmt)
    elif args.cmd == "ingest":
        _emit(svc.rebuild_index(rebuild=args.rebuild), "json")
    elif args.cmd == "discover":
        _emit(svc.discover_sources(include_zmd_remote=not args.offline), fmt)
    elif args.cmd == "search":
        _emit(
            svc.search_cann_docs(
                args.query,
                soc=args.soc,
                cann_version=args.cann,
                layer=args.layer,
                domain=args.domain,
                technology=args.technology,
                source=args.source,
                match=args.match,
                deep=args.deep,
                strict_compat=args.strict_compat,
                include_zmd=not args.no_zmd,
                top=args.top,
            ),
            fmt,
        )
    elif args.cmd == "code":
        _emit(svc.search_ascend_code(args.query, operator=args.operator, kind=args.kind, include_zmd=not args.no_zmd, top=args.top), fmt)
    elif args.cmd == "api":
        _emit(svc.find_api_usage(args.api_name, soc=args.soc, cann_version=args.cann, operator=args.operator, top=args.top), fmt)
    elif args.cmd == "patterns":
        _emit(
            svc.search_operator_patterns(
                args.query, operator=args.operator, bottleneck=args.bottleneck,
                soc=args.soc, cann_version=args.cann, evidence_min=args.evidence_min, top=args.top,
            ),
            fmt,
        )
    elif args.cmd == "errors":
        _emit(svc.search_errors(args.error_text, operator=args.operator, top=args.top), fmt)
    elif args.cmd == "read":
        _emit(svc.read_document(args.handle, max_chars=args.max_chars), fmt)
    elif args.cmd == "exp-query":
        _emit(
            svc.query_experiments(
                operator=args.operator, status=args.status, soc=args.soc, cann_version=args.cann,
                technique=args.technique, query=args.q, include_shapes=args.shapes, limit=args.limit,
            ),
            fmt,
        )
    elif args.cmd == "exp-record":
        if args.json_file:
            payload = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        else:
            payload = {
                "operator": args.operator,
                "hypothesis": args.hypothesis,
                "modification": args.modification,
                "status": args.status,
                "git_commit": args.git_commit,
                "parent_commit": args.parent_commit,
                "soc": args.soc,
                "cann_version": args.cann,
                "correctness": args.correctness,
                "baseline_us": args.baseline_us,
                "candidate_us": args.candidate_us,
                "failure_reason": args.failure_reason,
                "bottleneck": args.bottleneck,
                "notes": args.notes,
            }
        _emit(svc.record_experiment(**payload), fmt)
    elif args.cmd == "exp-compare":
        _emit(svc.compare_experiments(args.exp_a, args.exp_b), fmt)
    elif args.cmd == "leaderboard":
        _emit(svc.get_case_leaderboard(args.operator, soc=args.soc, limit=args.limit), fmt)
    elif args.cmd == "msprof":
        metrics = json.loads(args.metrics_json) if args.metrics_json else None
        _emit(
            svc.analyze_msprof(
                operator=args.operator,
                case_name=args.case_name,
                soc=args.soc,
                cann_version=args.cann,
                actual_us=args.actual_us,
                read_bytes=args.read_bytes,
                write_bytes=args.write_bytes,
                flops=args.flops,
                compute_unit=args.compute_unit,
                dtype=args.dtype,
                metrics=metrics,
                msprof_path=args.msprof_path,
            ),
            fmt,
        )
    elif args.cmd == "index-repo":
        _emit(svc.index_repo(args.repo_path, operator_hint=args.operator), fmt)
    elif args.cmd == "sync-zmd":
        _emit(svc.sync_zmd(source=args.source, domain=args.domain, technology=args.technology, query=args.q, limit=args.limit), fmt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
