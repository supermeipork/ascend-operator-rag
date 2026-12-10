"""Unified REST HTTP API + OpenAPI 3.1 + Streamable HTTP MCP (/mcp) Server (zero third-party web framework deps)."""
from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .config import RAGConfig, load_config
from .mcp_server import MCP_TOOLS, dispatch_jsonrpc
from .service import AscendRAGService, format_as_markdown


LLMS_TXT = """# Ascend Operator Intelligence RAG — Unified Agent API

> Unified Local Ascend Corpus (1,073 docs, 1,780 benchmarks, 166 error signatures, 19 curated cases, Code Graph, Live Experiment Memory, msprof Roofline) + Federated ZMD Wiki (30+ Ascend/CANN KBs, 35,156+ cards).

## Recommended Agent Loop
1. `GET /api/discover` -> Inspect coverage & target SoC/CANN.
2. `GET /api/search?q=<query>&format=md` -> 5-way hybrid search (local + ZMD 30 KBs, hardware/CANN compatibility reranked).
3. `GET /api/api-usage?api=<DataCopyPad>&format=md` -> Exact API constraints, pitfalls, Code Graph callers, experiments.
4. `GET /api/doc?handle=<handle>&format=md` -> Read full local file or `zmd:<path>` card (auto-cached locally).
5. `POST /api/msprof/analyze` -> Compute 910B4/910B3 Roofline T_min, efficiency %, bottleneck diagnosis + matching playbooks.
6. `GET /api/experiments?operator=<Op>` -> Check past wins, failures, rollbacks before editing code.
7. `POST /api/experiments` -> Record every round (success OR failure/rollback) with git_commit, hypothesis, per_shape_results.
8. `GET /api/experiments/compare?exp_a=...&exp_b=...` & `GET /api/leaderboard?operator=<Op>` -> Track per-case champions.

## MCP Streamable HTTP Endpoint
- `POST /mcp` (JSON-RPC 2.0: `initialize`, `tools/list`, `tools/call`)
- OpenAPI 3.1: `GET /openapi.json`
"""


def build_openapi(host: str, port: int) -> dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Ascend Operator Intelligence RAG API",
            "version": "1.0.0",
            "description": "Unified Local Ascend Corpus + ZMD Wiki 30+ KBs + Code Graph + Experiment Memory + msprof Roofline + Streamable HTTP MCP.",
        },
        "servers": [{"url": f"http://{host}:{port}"}],
        "paths": {
            "/health": {"get": {"summary": "Health check"}},
            "/llms.txt": {"get": {"summary": "LLM agent usage guide"}},
            "/api/discover": {"get": {"summary": "Inspect local, Tier-5 headers, Causal Rules & ZMD Wiki 30-KB coverage"}},
            "/api/brief": {"post": {"summary": "Build Zero-Noise Optimization Decision Brief from Hardware State Vector"}},
            "/api/audit": {"post": {"summary": "Static Tree-sitter AST + 192KB UB + 512B Bank + Dtype AscendC Kernel Auditor"}},
            "/api/header": {"get": {"summary": "Tier-5 CANN 9.2.1 real C++ header & Ascend910B4.ini intrinsic dtype lookup"}},
            "/api/rules": {"get": {"summary": "State-matched Conditional Causal Rule Cards & cross-operator Motif transfer"}},
            "/api/search": {"get": {"summary": "5-way hybrid search across local + ZMD Wiki"}},
            "/api/code": {"get": {"summary": "Code + Code Graph dependency search"}},
            "/api/api-usage": {"get": {"summary": "Exact AscendC/CANN API constraints & callers"}},
            "/api/patterns": {"get": {"summary": "Operator optimization patterns & curated cases"}},
            "/api/errors": {"get": {"summary": "Compile/runtime/EZ error diagnosis"}},
            "/api/doc": {"get": {"summary": "Read full document or zmd:<path> card"}},
            "/api/experiments": {
                "get": {"summary": "Query experiment memory"},
                "post": {"summary": "Record new optimization experiment"},
            },
            "/api/experiments/compare": {"get": {"summary": "Compare two experiments/commits per shape"}},
            "/api/leaderboard": {"get": {"summary": "Per-case champion leaderboard"}},
            "/api/msprof/analyze": {"post": {"summary": "Analyze msprof metrics with 910B4 Roofline model"}},
            "/api/runner/correctness": {"post": {"summary": "Run configured correctness command"}},
            "/api/runner/benchmark": {"post": {"summary": "Run configured benchmark command"}},
            "/api/repo/index": {"post": {"summary": "Index a local operator git repository into Code Graph"}},
            "/api/zmd/sync": {"post": {"summary": "Sync a ZMD domain/source batch into local cache"}},
            "/mcp": {"post": {"summary": "Streamable HTTP MCP JSON-RPC 2.0 endpoint", "x-tools-count": len(MCP_TOOLS)}},
        },
    }


def make_handler(svc: AscendRAGService, host: str, port: int):
    openapi_doc = build_openapi(host, port)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep stdout/stderr clean

        def _send(self, code: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Mcp-Session-Id")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_data(self, data: Any, fmt: str = "json", code: int = 200) -> None:
            if fmt == "md":
                self._send(code, format_as_markdown(data).encode("utf-8"), "text/markdown; charset=utf-8")
            else:
                self._send(code, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def do_OPTIONS(self) -> None:
            self._send(204, b"")

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
            fmt = qs.get("format", "json")

            try:
                if path in {"/", "/health"}:
                    self._send_data({"status": "ok", "service": "ascend-operator-rag", "version": "1.0.0", "mcp_endpoint": "/mcp"})
                elif path == "/llms.txt":
                    self._send(200, LLMS_TXT.encode("utf-8"), "text/markdown; charset=utf-8")
                elif path == "/openapi.json":
                    self._send_data(openapi_doc)
                elif path == "/api/discover":
                    self._send_data(svc.discover_sources(include_zmd_remote=qs.get("zmd", "1") != "0"), fmt)
                elif path == "/api/header":
                    self._send_data(
                        svc.lookup_cann_header(
                            query=qs.get("q", qs.get("name", "")),
                            kind=qs.get("kind"),
                            limit=int(qs.get("limit", "10")),
                        ),
                        fmt,
                    )
                elif path == "/api/rules":
                    self._send_data(
                        svc.match_causal_rules(
                            operator=qs.get("operator", ""),
                            motif=qs.get("motif"),
                            bottleneck=qs.get("bottleneck"),
                            query=qs.get("q", ""),
                            limit=int(qs.get("limit", "8")),
                        ),
                        fmt,
                    )
                elif path == "/api/search":
                    self._send_data(
                        svc.search_cann_docs(
                            query=qs.get("q", ""),
                            soc=qs.get("soc"),
                            cann_version=qs.get("cann"),
                            layer=qs.get("layer"),
                            domain=qs.get("domain"),
                            technology=qs.get("technology"),
                            source=qs.get("source"),
                            match=qs.get("match", "text"),
                            deep=qs.get("deep") in {"1", "true"},
                            strict_compat=qs.get("strict_compat") in {"1", "true"},
                            include_zmd=qs.get("zmd", "1") != "0",
                            top=int(qs.get("top", qs.get("limit", "8"))),
                        ),
                        fmt,
                    )
                elif path == "/api/code":
                    self._send_data(
                        svc.search_ascend_code(
                            query=qs.get("q", ""),
                            operator=qs.get("operator"),
                            kind=qs.get("kind"),
                            include_zmd=qs.get("zmd", "1") != "0",
                            top=int(qs.get("top", "8")),
                        ),
                        fmt,
                    )
                elif path == "/api/api-usage":
                    self._send_data(
                        svc.find_api_usage(
                            api_name=qs.get("api", qs.get("q", "")),
                            soc=qs.get("soc"),
                            cann_version=qs.get("cann"),
                            operator=qs.get("operator"),
                            top=int(qs.get("top", "8")),
                        ),
                        fmt,
                    )
                elif path == "/api/patterns":
                    self._send_data(
                        svc.search_operator_patterns(
                            query=qs.get("q", ""),
                            operator=qs.get("operator"),
                            bottleneck=qs.get("bottleneck"),
                            soc=qs.get("soc"),
                            cann_version=qs.get("cann"),
                            evidence_min=qs.get("evidence_min"),
                            top=int(qs.get("top", "8")),
                        ),
                        fmt,
                    )
                elif path == "/api/errors":
                    self._send_data(
                        svc.search_errors(
                            error_text=qs.get("q", ""),
                            operator=qs.get("operator"),
                            top=int(qs.get("top", "8")),
                        ),
                        fmt,
                    )
                elif path == "/api/doc":
                    self._send_data(
                        svc.read_document(
                            handle=qs.get("handle", qs.get("p", "")),
                            max_chars=int(qs.get("max_chars", "45000")),
                        ),
                        fmt,
                    )
                elif path == "/api/experiments":
                    self._send_data(
                        svc.query_experiments(
                            operator=qs.get("operator"),
                            status=qs.get("status"),
                            soc=qs.get("soc"),
                            cann_version=qs.get("cann"),
                            technique=qs.get("technique"),
                            query=qs.get("q"),
                            include_shapes=qs.get("shapes") in {"1", "true"},
                            limit=int(qs.get("limit", "15")),
                        ),
                        fmt,
                    )
                elif path == "/api/experiments/compare":
                    self._send_data(svc.compare_experiments(qs.get("exp_a", ""), qs.get("exp_b", "")), fmt)
                elif path == "/api/leaderboard":
                    self._send_data(
                        svc.get_case_leaderboard(
                            operator=qs.get("operator", ""),
                            soc=qs.get("soc"),
                            limit=int(qs.get("limit", "60")),
                        ),
                        fmt,
                    )
                else:
                    self._send_data({"error": f"Unknown GET endpoint: {path}"}, code=404)
            except Exception as exc:
                self._send_data({"error": str(exc)}, code=500)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
            fmt = qs.get("format", "json")

            try:
                body = self._read_json_body()
                if path == "/mcp":
                    profile = qs.get("profile", "full")
                    resp = dispatch_jsonrpc(svc, body, profile=profile)
                    if resp is None:
                        self._send(202, b"")
                    else:
                        self._send(200, json.dumps(resp, ensure_ascii=False).encode("utf-8"))
                elif path == "/api/experiments":
                    self._send_data(svc.record_experiment(**body), fmt)
                elif path == "/api/brief":
                    self._send_data(svc.build_optimization_brief(**body), fmt)
                elif path == "/api/audit":
                    self._send_data(svc.audit_ascendc_kernel(**body), fmt)
                elif path == "/api/msprof/analyze":
                    self._send_data(svc.analyze_msprof(**body), fmt)
                elif path == "/api/runner/correctness":
                    self._send_data(svc.run_correctness(**body), fmt)
                elif path == "/api/runner/benchmark":
                    self._send_data(svc.run_benchmark(**body), fmt)
                elif path == "/api/repo/index":
                    self._send_data(svc.index_repo(**body), fmt)
                elif path == "/api/zmd/sync":
                    self._send_data(svc.sync_zmd(**body), fmt)
                else:
                    self._send_data({"error": f"Unknown POST endpoint: {path}"}, code=404)
            except Exception as exc:
                self._send_data({"error": str(exc)}, code=500)

    return Handler


def run_server(cfg: RAGConfig | None = None, host: str | None = None, port: int | None = None) -> None:
    config = cfg or load_config()
    svc = AscendRAGService(config)
    h = host or config.http_host
    p = port or config.http_port
    server = ThreadingHTTPServer((h, p), make_handler(svc, h, p))
    print(f"Ascend Operator RAG HTTP + Streamable MCP server listening on http://{h}:{p} (MCP: http://{h}:{p}/mcp)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
