"""Unified Service Facade for Ascend Operator Intelligence RAG — shared by MCP, HTTP, CLI, DSH, and Pi."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .ast_auditor import HAS_TREE_SITTER, audit_ascendc_kernel
from .brief import build_optimization_brief, format_brief_markdown, lookup_tier5_header_truth
from .code_graph import index_repository, query_code_graph
from .config import RAGConfig, load_config
from .db import get_connection, init_db
from .experiments import compare_experiments, get_case_leaderboard, query_experiments, record_experiment
from .ingest import ingest_all
from .profiler import analyze_msprof
from .retrieval import HybridRetriever
from .rules import infer_motif, match_causal_rules
from .runner import run_shell_hook
from .silicon_engines import inspect_kernel_isa, rank_compass_headroom, solve_ub_schedule
from .zmd_client import ZMDWikiClient


class AscendRAGService:
    def __init__(self, cfg: RAGConfig | None = None):
        self.cfg = cfg or load_config()
        init_db(self.cfg.db_path).close()
        self.retriever = HybridRetriever(self.cfg)
        self.zmd = ZMDWikiClient(self.cfg)

    # 1. search_cann_docs
    def search_cann_docs(
        self,
        query: str,
        *,
        soc: str | None = None,
        cann_version: str | None = None,
        layer: str | None = None,
        domain: str | None = None,
        technology: str | None = None,
        source: str | None = None,
        match: str = "text",
        deep: bool = False,
        strict_compat: bool = False,
        include_zmd: bool = True,
        top: int = 8,
    ) -> dict[str, Any]:
        return self.retriever.hybrid_search(
            query,
            top=top,
            include_zmd=include_zmd,
            match=match,
            layer=layer,
            soc=soc,
            cann_version=cann_version,
            strict_compat=strict_compat,
            zmd_source=source,
            zmd_domain=domain,
            zmd_technology=technology,
            zmd_deep=deep,
        )

    # 2. search_ascend_code
    def search_ascend_code(
        self,
        query: str,
        *,
        operator: str | None = None,
        kind: str | None = None,
        include_zmd: bool = True,
        top: int = 8,
    ) -> dict[str, Any]:
        res = self.retriever.hybrid_search(
            query,
            top=top,
            include_zmd=include_zmd,
            include_code_graph=True,
            match="literal" if " " not in query.strip() else "text",
            operator=operator,
            zmd_domain="ops",
            zmd_technology="ascendc",
        )
        if kind:
            res["code_graph"] = query_code_graph(self.cfg.db_path, query, operator=operator, kind=kind, limit=8)
        return res

    # 3. find_api_usage
    def find_api_usage(
        self,
        api_name: str,
        *,
        soc: str | None = None,
        cann_version: str | None = None,
        operator: str | None = None,
        top: int = 8,
    ) -> dict[str, Any]:
        # Literal search across local corpus + ZMD Wiki (cannbot-skills / cann-docs / asc-stl)
        docs = self.retriever.hybrid_search(
            api_name,
            top=top,
            include_zmd=True,
            include_code_graph=True,
            match="literal",
            operator=operator,
            soc=soc,
            cann_version=cann_version,
        )
        # Also query code graph for symbols that call this API
        conn = get_connection(self.cfg.db_path)
        try:
            callers = conn.execute(
                """
                SELECT s.symbol_key, s.name, s.kind, s.operator, s.file_path, s.line_start, s.signature
                FROM code_edges e
                JOIN code_symbols s ON s.symbol_key = e.src_symbol
                WHERE LOWER(e.dst_symbol) = LOWER(?) OR LOWER(s.apis_used) LIKE ?
                LIMIT 12
                """,
                (f"api::{api_name}", f"%{api_name.lower()}%"),
            ).fetchall()
            api_callers = [dict(c) for c in callers]
        finally:
            conn.close()

        exps = query_experiments(self.cfg, query=api_name, operator=operator, limit=5)
        header_truth = lookup_tier5_header_truth(self.cfg, [api_name], limit_per_api=6)
        return {
            "api_name": api_name,
            "target_env": docs["target_env"],
            "tier5_cann_header_truth": header_truth,
            "docs_and_guides": docs["results"],
            "code_graph_callers": api_callers,
            "related_experiments": exps,
        }

    # 3b. lookup_cann_header (direct Tier-5 CANN 9.2.1 header & Ascend910B4.ini intrinsic lookup)
    def lookup_cann_header(self, query: str, *, kind: str | None = None, limit: int = 12) -> dict[str, Any]:
        from .db import tokenize_for_fts

        conn = get_connection(self.cfg.db_path)
        try:
            # Exact name match first
            where = ["LOWER(name) = LOWER(?)"]
            params: list[Any] = [query.strip()]
            if kind:
                where.append("kind = ?")
                params.append(kind)
            rows = conn.execute(
                f"SELECT name, kind, cann_version, soc, header_path, line_num, signature, doc FROM cann_api_truth WHERE {' AND '.join(where)} ORDER BY id LIMIT ?",
                params + [limit],
            ).fetchall()

            if len(rows) < limit:
                toks = list(dict.fromkeys(tokenize_for_fts(query).split()))[:10]
                if toks:
                    expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in toks if t)
                    kw_filter = " AND t.kind = ?" if kind else ""
                    fts_params: list[Any] = [expr] + ([kind] if kind else []) + [limit]
                    fts_rows = conn.execute(
                        f"""
                        SELECT t.name, t.kind, t.cann_version, t.soc, t.header_path, t.line_num, t.signature, t.doc
                        FROM cann_api_truth_fts
                        JOIN cann_api_truth t ON t.id = cann_api_truth_fts.rowid
                        WHERE cann_api_truth_fts MATCH ?{kw_filter}
                        ORDER BY bm25(cann_api_truth_fts, 4.0, 1.5, 1.0)
                        LIMIT ?
                        """,
                        fts_params,
                    ).fetchall()
                    seen = {(r["name"], r["signature"][:80]) for r in rows}
                    for fr in fts_rows:
                        k = (fr["name"], fr["signature"][:80])
                        if k not in seen:
                            seen.add(k)
                            rows.append(fr)
                            if len(rows) >= limit:
                                break
            return {
                "query": query,
                "cann_version": self.cfg.target_cann_version,
                "soc": self.cfg.target_soc,
                "count": len(rows),
                "declarations": [dict(r) for r in rows],
            }
        finally:
            conn.close()

    # 3c. match_causal_rules
    def match_causal_rules(
        self,
        *,
        operator: str = "",
        motif: str | None = None,
        bottleneck: str | None = None,
        query: str = "",
        limit: int = 8,
    ) -> dict[str, Any]:
        resolved_motif = motif or infer_motif(operator, query)
        rules = match_causal_rules(self.cfg, motif=resolved_motif, bottleneck=bottleneck, query=query, limit=limit)
        return {"motif": resolved_motif, "bottleneck": bottleneck, "count": len(rules), "rules": rules}

    # 3d. build_optimization_brief (Hardware State Vector -> Zero-Noise Decision Brief)
    def build_optimization_brief(self, **kwargs: Any) -> dict[str, Any]:
        return build_optimization_brief(self.cfg, self.retriever, **kwargs)

    # 3e. audit_ascendc_kernel (Pre-compile Tree-sitter AST + 192KB UB + 512B Bank + Sync + 910B4 Dtype Auditor)
    def audit_ascendc_kernel(
        self,
        code_or_path: str,
        *,
        soc: str | None = None,
        dtype: str = "fp16",
    ) -> dict[str, Any]:
        target_soc = soc or self.cfg.target_soc
        hw = self.cfg.hardware_profile(target_soc)
        return audit_ascendc_kernel(
            code_or_path,
            soc=target_soc,
            dtype=dtype,
            ub_limit_bytes=int(hw.get("ub_bytes_per_aiv", 196608)),
        )

    # 4. search_operator_patterns
    def search_operator_patterns(
        self,
        query: str,
        *,
        operator: str | None = None,
        bottleneck: str | None = None,
        soc: str | None = None,
        cann_version: str | None = None,
        evidence_min: str | None = None,
        top: int = 8,
    ) -> dict[str, Any]:
        # Search curated cases table directly + hybrid docs (with ZMD Optimization/Operator cards)
        conn = get_connection(self.cfg.db_path)
        try:
            where = []
            params: list[Any] = []
            if operator:
                where.append("LOWER(operator) LIKE ?")
                params.append(f"%{operator.lower()}%")
            if bottleneck:
                where.append("(LOWER(bottleneck) LIKE ? OR LOWER(cause) LIKE ? OR LOWER(solution) LIKE ?)")
                bl = f"%{bottleneck.lower()}%"
                params.extend([bl, bl, bl])
            if query:
                ql = f"%{query.lower()}%"
                where.append("(LOWER(title) LIKE ? OR LOWER(symptom) LIKE ? OR LOWER(cause) LIKE ? OR LOWER(solution) LIKE ? OR LOWER(operator) LIKE ?)")
                params.extend([ql, ql, ql, ql, ql])
            sql = "SELECT * FROM curated_cases"
            if where:
                sql += " WHERE " + " AND ".join(where)
            sql += " LIMIT 10"
            curated = [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

        docs = self.retriever.hybrid_search(
            f"{operator or ''} {bottleneck or ''} {query}".strip(),
            top=top,
            include_zmd=True,
            operator=operator,
            bottleneck=bottleneck,
            soc=soc,
            cann_version=cann_version,
            evidence_min=evidence_min,
            zmd_type="Optimization" if not operator else None,
        )
        exps = query_experiments(self.cfg, operator=operator, query=query if not operator else None, limit=6)
        motif = infer_motif(operator or "", query)
        causal = match_causal_rules(self.cfg, motif=motif, bottleneck=bottleneck, query=f"{operator or ''} {query}", limit=5)
        return {
            "query": query,
            "operator": operator,
            "motif": motif,
            "bottleneck": bottleneck,
            "causal_rules": causal,
            "curated_cases": curated,
            "pattern_docs": docs["results"],
            "historical_experiments": exps,
        }

    # 5. search_errors
    def search_errors(self, error_text: str, *, operator: str | None = None, top: int = 8) -> dict[str, Any]:
        from .db import tokenize_for_fts

        conn = get_connection(self.cfg.db_path)
        local_errs: list[dict[str, Any]] = []
        try:
            toks = list(dict.fromkeys(tokenize_for_fts(error_text).split()))[:14]
            if toks:
                expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in toks if t)
                rows = conn.execute(
                    """
                    SELECT e.*, bm25(error_signatures_fts) AS rank
                    FROM error_signatures_fts
                    JOIN error_signatures e ON e.rowid = error_signatures_fts.rowid
                    WHERE error_signatures_fts MATCH ?
                    ORDER BY rank LIMIT ?
                    """,
                    (expr, top),
                ).fetchall()
                for r in rows:
                    ops = json.loads(r["operators"] or "[]")
                    if operator and not any(operator.lower() in o.lower() for o in ops):
                        continue
                    local_errs.append({
                        "error_id": r["error_id"],
                        "signature": r["signature"],
                        "operators": ops,
                        "error_codes": json.loads(r["error_codes"] or "[]"),
                        "status": r["status"],
                        "resolution": r["resolution"],
                    })
        except Exception:
            pass
        finally:
            conn.close()

        zmd_trouble = self.zmd.search(query=error_text[:120], domain="troubleshooting", limit=5) if self.cfg.zmd_enabled else {"results": []}
        docs = self.retriever.hybrid_search(error_text[:200], top=5, include_zmd=False, operator=operator)
        return {
            "error_query": error_text,
            "local_error_signatures": local_errs,
            "zmd_troubleshooting": [
                {"handle": f"zmd:{r['path']}", "title": r.get("title"), "snippet": r.get("snippet"), "url": r.get("content_url")}
                for r in (zmd_trouble.get("results") or [])
            ],
            "related_docs": docs["results"],
        }

    # 6. read_document (unified local file OR zmd:<path> card OR experiment)
    def read_document(self, handle: str, *, max_chars: int = 45000) -> dict[str, Any]:
        h = handle.strip()
        if h.startswith("zmd:"):
            card = self.zmd.read_card(h)
            if "error" in card:
                return card
            return {
                "handle": f"zmd:{card.get('path', h.removeprefix('zmd:'))}",
                "origin": "zmd",
                "title": card.get("title", ""),
                "source": card.get("source", ""),
                "type": card.get("type", ""),
                "status": card.get("status", ""),
                "platforms": card.get("platforms", []),
                "url": card.get("content_url", ""),
                "cached": card.get("_cached", False),
                "content": (card.get("body") or "")[:max_chars],
            }

        if h.startswith("experiments/") or h.startswith("exp:"):
            exp_id = h.split("/", 1)[-1].removeprefix("exp:")
            conn = get_connection(self.cfg.db_path)
            try:
                row = conn.execute("SELECT * FROM experiments WHERE experiment_id=?", (exp_id,)).fetchone()
                if not row:
                    return {"error": f"Experiment not found: {exp_id}"}
                shapes = [dict(s) for s in conn.execute("SELECT * FROM experiment_shapes WHERE experiment_id=?", (exp_id,)).fetchall()]
                return {"handle": h, "origin": "experiment", "experiment": dict(row), "shapes": shapes}
            finally:
                conn.close()

        # Look up in documents table for abs_path
        conn = get_connection(self.cfg.db_path)
        try:
            row = conn.execute("SELECT abs_path, file_path, layer, origin FROM documents WHERE file_path=? LIMIT 1", (h,)).fetchone()
        finally:
            conn.close()

        if row and row["abs_path"]:
            p = Path(row["abs_path"])
            if p.is_file():
                text = p.read_text(encoding="utf-8-sig", errors="ignore")
                return {
                    "handle": h,
                    "origin": row["origin"],
                    "layer": row["layer"],
                    "abs_path": str(p),
                    "content": text[:max_chars],
                }

        # Fallback relative to local_rag_source/corpus
        fallback = (self.cfg.local_rag_source / "corpus" / h).resolve()
        corpus_root = (self.cfg.local_rag_source / "corpus").resolve()
        if fallback.is_relative_to(corpus_root) and fallback.is_file():
            return {
                "handle": h,
                "origin": "local",
                "abs_path": str(fallback),
                "content": fallback.read_text(encoding="utf-8-sig", errors="ignore")[:max_chars],
            }

        return {"error": f"Document not found: {handle}"}

    # 7. query_experiments
    def query_experiments(self, **kwargs: Any) -> dict[str, Any]:
        rows = query_experiments(self.cfg, **kwargs)
        return {"count": len(rows), "experiments": rows}

    # 8. record_experiment
    def record_experiment(self, **kwargs: Any) -> dict[str, Any]:
        return record_experiment(self.cfg, **kwargs)

    # 9. compare_experiments
    def compare_experiments(self, exp_a: str, exp_b: str) -> dict[str, Any]:
        return compare_experiments(self.cfg, exp_a, exp_b)

    # 10. get_case_leaderboard
    def get_case_leaderboard(self, operator: str, *, soc: str | None = None, limit: int = 60) -> dict[str, Any]:
        return get_case_leaderboard(self.cfg, operator, soc=soc, limit=limit)

    # 11. analyze_msprof (with automatic RAG recommendation lookup!)
    def analyze_msprof(self, *, attach_rag_evidence: bool = True, **kwargs: Any) -> dict[str, Any]:
        report = analyze_msprof(self.cfg, **kwargs)
        if "error" in report:
            return report
        if attach_rag_evidence:
            primary = report["diagnosis"]["primary_bottleneck"]
            op = report["operator"]
            q = report["diagnosis"]["suggested_rag_queries"][0] if report["diagnosis"]["suggested_rag_queries"] else primary
            rag_hits = self.retriever.hybrid_search(
                f"{op} {q}",
                top=5,
                include_zmd=True,
                bottleneck=primary if primary in {"memory_bound", "scalar_overhead", "pipeline_bubble", "load_imbalance", "bank_conflict"} else None,
                soc=report["soc"],
                cann_version=report["cann_version"],
                max_chars=600,
            )
            past_exps = query_experiments(self.cfg, operator=op, limit=4)
            report["rag_evidence"] = rag_hits["results"]
            report["related_experiments"] = past_exps
        return report

    # 12. run_correctness / run_benchmark
    def run_correctness(self, command: str | None = None, cwd: str | None = None, timeout_sec: int | None = None) -> dict[str, Any]:
        return run_shell_hook(self.cfg, kind="correctness", command=command, cwd=cwd, timeout_sec=timeout_sec)

    def run_benchmark(self, command: str | None = None, cwd: str | None = None, timeout_sec: int | None = None) -> dict[str, Any]:
        return run_shell_hook(self.cfg, kind="benchmark", command=command, cwd=cwd, timeout_sec=timeout_sec)

    # 13. index_repository / ingest / sync_zmd / discover_sources
    def index_repo(self, repo_path: str, operator_hint: str = "") -> dict[str, Any]:
        return index_repository(self.cfg.db_path, Path(repo_path), operator_hint=operator_hint)

    def rebuild_index(self, rebuild: bool = False) -> dict[str, Any]:
        return ingest_all(self.cfg, rebuild=rebuild)

    def sync_zmd(self, **kwargs: Any) -> dict[str, Any]:
        return self.zmd.sync_domain(**kwargs)

    def discover_sources(self, include_zmd_remote: bool = True) -> dict[str, Any]:
        conn = get_connection(self.cfg.db_path)
        try:
            doc_total = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            by_layer = {
                r["layer"]: r["cnt"]
                for r in conn.execute("SELECT layer, COUNT(*) AS cnt FROM documents GROUP BY layer ORDER BY cnt DESC").fetchall()
            }
            sym_cnt = conn.execute("SELECT COUNT(*) FROM code_symbols").fetchone()[0]
            edge_cnt = conn.execute("SELECT COUNT(*) FROM code_edges").fetchone()[0]
            case_cnt = conn.execute("SELECT COUNT(*) FROM curated_cases").fetchone()[0]
            err_cnt = conn.execute("SELECT COUNT(*) FROM error_signatures").fetchone()[0]
            exp_cnt = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
            shape_cnt = conn.execute("SELECT COUNT(*) FROM experiment_shapes").fetchone()[0]
            prof_cnt = conn.execute("SELECT COUNT(*) FROM msprof_reports").fetchone()[0]
            zmd_cached_cards = conn.execute("SELECT COUNT(*) FROM zmd_card_cache").fetchone()[0]
            truth_cnt = conn.execute("SELECT COUNT(*) FROM cann_api_truth").fetchone()[0]
            rule_cnt = conn.execute("SELECT COUNT(*) FROM causal_rules").fetchone()[0]
            vec_row = conn.execute("SELECT COUNT(*) AS c, MAX(model) AS m FROM doc_vectors").fetchone()
        finally:
            conn.close()

        zmd_info = self.zmd.discover() if (include_zmd_remote and self.cfg.zmd_enabled) else {"enabled": False}
        return {
            "target_env": {"soc": self.cfg.target_soc, "cann_version": self.cfg.target_cann_version},
            "engines": {
                "ast_engine": "tree-sitter-cpp" if HAS_TREE_SITTER else "regex-fallback",
                "vector_count": int(vec_row["c"]) if vec_row else 0,
                "vector_model": vec_row["m"] if vec_row else "",
                "reranker_model": self.retriever.neural.rerank_model_id,
            },
            "local_index": {
                "document_chunks": doc_total,
                "by_layer": by_layer,
                "tier5_cann_header_truth": truth_cnt,
                "causal_rule_cards": rule_cnt,
                "empirical_910b4_calibrated": self.cfg.calibration_json_path.is_file(),
                "code_symbols": sym_cnt,
                "code_edges": edge_cnt,
                "curated_cases": case_cnt,
                "error_signatures": err_cnt,
                "experiments": exp_cnt,
                "experiment_shape_records": shape_cnt,
                "msprof_reports": prof_cnt,
                "zmd_cached_cards_local": zmd_cached_cards,
            },
            "zmd_wiki_federation": {
                "enabled": self.cfg.zmd_enabled,
                "base_url": self.cfg.zmd_base_url,
                "total_cards": zmd_info.get("cards"),
                "sources_count": len(zmd_info.get("sources") or []) if isinstance(zmd_info.get("sources"), (list, dict)) else 30,
                "top_domains": dict(list((zmd_info.get("domains") or {}).items())[:15]) if isinstance(zmd_info.get("domains"), dict) else {},
                "cached": zmd_info.get("_cached"),
                "error": zmd_info.get("error"),
            },
        }

    # 20. inspect_kernel_isa (v4.0 msobjdump ISA diagnostic & diff)
    def inspect_kernel_isa(
        self,
        target_path: str = "",
        *,
        baseline_path: str | None = None,
        remote_host: str | None = "nb",
        disasm_text: str | None = None,
        baseline_disasm_text: str | None = None,
    ) -> dict[str, Any]:
        return inspect_kernel_isa(
            target_path,
            baseline_path=baseline_path,
            remote_host=remote_host,
            disasm_text=disasm_text,
            baseline_disasm_text=baseline_disasm_text,
        )

    # 21. rank_compass_headroom (v4.0 exact scoring-gradient & 50-case Niche Hit-List)
    def rank_compass_headroom(
        self,
        compass_json_or_path: str,
        *,
        tbest_json_or_path: str | None = None,
        remote_host: str | None = "nb",
        top_k: int = 12,
    ) -> dict[str, Any]:
        return rank_compass_headroom(
            compass_json_or_path,
            tbest_json_or_path=tbest_json_or_path,
            remote_host=remote_host,
            top_k=top_k,
        )

    # 22. solve_ub_schedule (v4.0 deterministic 192KB UB + 512B Bank-Group + EVENT_ID solver)
    def solve_ub_schedule(
        self,
        buffers: list[dict[str, Any]],
        *,
        ub_limit_bytes: int = 196608,
        bank_group_cycle: int = 512,
        bank_safe_offset: int = 256,
        align_bytes: int = 32,
        max_event_ids: int = 8,
    ) -> dict[str, Any]:
        return solve_ub_schedule(
            buffers,
            ub_limit_bytes=ub_limit_bytes,
            bank_group_cycle=bank_group_cycle,
            bank_safe_offset=bank_safe_offset,
            align_bytes=align_bytes,
            max_event_ids=max_event_ids,
        )


def format_as_markdown(data: Any, title: str = "") -> str:
    """Compact token-efficient Markdown formatter for LLM agents (DSH / Pi / Codex / Claude)."""
    if not isinstance(data, dict):
        return json.dumps(data, ensure_ascii=False, indent=2)

    if data.get("brief_type") == "operator_optimization_decision_brief_v2":
        return format_brief_markdown(data)

    lines: list[str] = []
    if title:
        lines.append(f"# {title}\n")

    # Hybrid search results
    if "results" in data and isinstance(data["results"], list):
        env = data.get("target_env", {})
        cnts = data.get("counts", {})
        lines.append(f"Env: `{env.get('soc', '')}` / CANN `{env.get('cann_version', '')}` | Returned: {cnts.get('returned', len(data['results']))} (local={cnts.get('local_candidates', 0)}, zmd={cnts.get('zmd_candidates', 0)})\n")
        for i, r in enumerate(data["results"], 1):
            lines.append(f"## [{i}] {r.get('heading', '')} (`{r.get('score')}`)")
            lines.append(f"- Handle: `{r.get('handle')}` | Layer: `{r.get('layer')}` | Evidence: `{r.get('evidence_level')}` | Compat: `{r.get('compat_note')}`")
            if r.get("url"):
                lines.append(f"- URL: {r['url']}")
            lines.append(r.get("excerpt", "").strip())
            lines.append("")
        if data.get("code_graph"):
            lines.append("## Code Graph Symbols & Dependencies")
            for g in data["code_graph"]:
                outs = ", ".join(f"{e['relation']}->{e['target']}" for e in g.get("outgoing", [])[:6])
                lines.append(f"- **{g['name']}** (`{g['kind']}`) @ `{g['file_path']}:{g['line_start']}` | `{g.get('signature', '')}`")
                if outs:
                    lines.append(f"  - Edges: {outs}")
        return "\n".join(lines).strip()

    # Read document
    if "content" in data and "handle" in data:
        lines.append(f"# {data.get('title') or data['handle']}")
        lines.append(f"- Handle: `{data['handle']}` | Origin: `{data.get('origin')}`" + (f" | URL: {data['url']}" if data.get("url") else ""))
        lines.append("")
        lines.append(data["content"])
        return "\n".join(lines)

    # msprof Roofline report
    if "roofline" in data and "diagnosis" in data:
        rf = data["roofline"]
        dg = data["diagnosis"]
        lines.append(f"# msprof & Roofline Diagnosis — {data.get('operator')} ({data.get('case_name') or 'all'})")
        lines.append(f"- Target: `{data.get('soc')}` / CANN `{data.get('cann_version')}` | Priority: **{rf.get('optimization_priority')}**")
        lines.append(f"- Actual: `{rf.get('actual_us')} us` | Roofline Lower Bound: `{rf.get('roofline_min_us')} us` | Efficiency: **{rf.get('roofline_efficiency_pct')}%** | Headroom: `{rf.get('headroom_us')} us`")
        lines.append(f"- Bandwidth: `{rf.get('achieved_bandwidth_gbs')} GB/s` ({rf.get('bandwidth_efficiency_pct')}% of effective HBM)")
        lines.append(f"- Primary Bottleneck: **`{dg.get('primary_bottleneck')}`** (Secondary: `{', '.join(dg.get('secondary_bottlenecks') or []) or 'none'}`)")
        lines.append(f"- Summary: {dg.get('summary')}")
        lines.append("\n### Recommended Actions")
        for a in dg.get("recommended_actions", []):
            lines.append(f"- {a}")
        if data.get("rag_evidence"):
            lines.append("\n### Matching RAG Evidence")
            for r in data["rag_evidence"][:4]:
                lines.append(f"- `{r['handle']}` ({r['evidence_level']}): {r['heading']} — {r['excerpt'][:220].replace(chr(10), ' ')}")
        return "\n".join(lines)

    # Experiments list
    if "experiments" in data and isinstance(data["experiments"], list):
        lines.append(f"Found {data.get('count', len(data['experiments']))} experiments:\n")
        for e in data["experiments"]:
            lines.append(
                f"- **{e['experiment_id']}** [{e['status']}] `{e['operator']}` ({e['soc']} CANN {e['cann_version']}): "
                f"{e.get('baseline_us')}us -> {e.get('candidate_us')}us (speedup={e.get('speedup')}x) | {e.get('hypothesis', '')[:120]}"
            )
            if e.get("failure_reason"):
                lines.append(f"  - Failure/Rollback: {e['failure_reason']}")
        return "\n".join(lines)

    return json.dumps(data, ensure_ascii=False, indent=2)
