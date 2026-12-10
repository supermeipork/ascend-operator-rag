"""5-Way Hybrid Retrieval Engine: BM25(FTS5) + Dense Vector + Structured Filter + Code Graph + ZMD Wiki 30-KB Federation + Hardware/Version Compatibility Reranker."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from .code_graph import query_code_graph
from .config import RAGConfig
from .db import get_connection, tokenize_for_fts
from .embeddings import NeuralEngine
from .zmd_client import ZMDWikiClient

EVIDENCE_BONUS = {
    "tier5_header_truth": 1.15,
    "tier4_measured_complete": 1.00,
    "tier3_measured_partial": 0.82,
    "tier2_documented": 0.68,
    "tier1_source_only": 0.50,
    "tier0_unverified": 0.25,
}

SOURCE_TYPE_MULT = {
    "experiment_record": 1.38,
    "curated_case": 1.32,
    "hardware_baseline": 1.28,
    "baseline_document": 1.05,
    "zmd_optimization": 1.18,
    "zmd_api": 1.18,
    "zmd_operator": 1.15,
    "zmd_runbook": 1.12,
    "zmd_guide": 1.02,
    "zmd_doc": 1.02,
    "code_file": 1.08,
    "error_index": 0.90,
    "execution_log": 0.85,
    "conversation": 0.65,
}


def _normalize_soc_family(soc: str | None) -> str:
    if not soc:
        return ""
    u = soc.upper()
    if "910B" in u or "ATLAS900A2" in u:
        return "Ascend910B"
    if "910C" in u:
        return "Ascend910C"
    if "950" in u:
        return "Ascend950"
    if "310" in u:
        return "Ascend310"
    return soc


def compute_compat_score(
    doc_soc_family: str,
    doc_soc_versions: list[str],
    doc_cann_major: str,
    doc_cann_versions: list[str],
    target_soc: str,
    target_cann: str,
    *,
    strict_compat: bool = False,
) -> tuple[float, str]:
    """Score hardware + CANN version compatibility (exact match > family match > generic > mismatch)."""
    target_family = _normalize_soc_family(target_soc)
    target_cann_major = target_cann.split(".", 1)[0] if target_cann else ""
    notes: list[str] = []

    # Hardware compatibility
    if target_soc and any(target_soc.lower() == s.lower() for s in doc_soc_versions):
        hw_score = 1.0
        notes.append(f"soc:exact({target_soc})")
    elif doc_soc_family and target_family and doc_soc_family == target_family:
        hw_score = 0.88
        notes.append(f"soc:family({doc_soc_family})")
    elif not doc_soc_family or doc_soc_family == "generic":
        hw_score = 0.65
        notes.append("soc:generic")
    else:
        if strict_compat:
            return -1.0, f"incompatible_soc({doc_soc_family}!={target_family})"
        hw_score = 0.15
        notes.append(f"soc:mismatch({doc_soc_family}!={target_family})")

    # CANN compatibility
    if target_cann and any(v.startswith(target_cann[:3]) for v in doc_cann_versions):
        cann_score = 1.0
        notes.append(f"cann:exact({target_cann})")
    elif doc_cann_major and target_cann_major and doc_cann_major == target_cann_major:
        cann_score = 0.85
        notes.append(f"cann:major({doc_cann_major}.x)")
    elif not doc_cann_major or doc_cann_major == "generic":
        cann_score = 0.70
        notes.append("cann:generic")
    else:
        if strict_compat:
            return -1.0, f"incompatible_cann({doc_cann_major}!={target_cann_major})"
        cann_score = 0.25
        notes.append(f"cann:mismatch({doc_cann_major}!={target_cann_major})")

    return round(0.6 * hw_score + 0.4 * cann_score, 3), ", ".join(notes)


def make_excerpt(body: str, query: str, limit: int = 1100) -> str:
    if len(body) <= limit:
        return body
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9_]{3,}|[\u4e00-\u9fff]{2,}", query)]
    low = body.lower()
    best_pos = 0
    for w in sorted(set(words), key=len, reverse=True):
        pos = low.find(w)
        if pos != -1:
            best_pos = max(0, pos - limit // 4)
            break
    prefix = "…" if best_pos > 0 else ""
    suffix = "…" if best_pos + limit < len(body) else ""
    return prefix + body[best_pos : best_pos + limit].rstrip() + suffix


class HybridRetriever:
    """Thread-safe 5-way hybrid retriever: FTS5 BM25 + Neural Dense Vector (RRF) + Cross-Encoder Rerank + ZMD Wiki 30-KB Federation."""

    def __init__(self, cfg: RAGConfig):
        self.cfg = cfg
        self.zmd = ZMDWikiClient(cfg)
        self.neural = NeuralEngine(cfg)
        self._vec_ids: np.ndarray | None = None
        self._vec_matrix: np.ndarray | None = None
        self._vec_count: int = -1
        self._vec_model: str = ""
        self._vec_dim: int = cfg.vector_dim

    def _ensure_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        conn = get_connection(self.cfg.db_path)
        try:
            cnt = conn.execute("SELECT COUNT(*) FROM doc_vectors").fetchone()[0]
            if self._vec_matrix is not None and cnt == self._vec_count:
                return self._vec_ids, self._vec_matrix  # type: ignore[return-value]
            rows = conn.execute("SELECT doc_id, dim, model, vec FROM doc_vectors ORDER BY doc_id").fetchall()
            if not rows:
                self._vec_ids = np.array([], dtype=np.int64)
                self._vec_matrix = np.zeros((0, self.cfg.vector_dim), dtype=np.float32)
                self._vec_count = 0
                self._vec_model = ""
                return self._vec_ids, self._vec_matrix
            dim = int(rows[0]["dim"])
            model = str(rows[0]["model"])
            valid_rows = [r for r in rows if int(r["dim"]) == dim]
            ids = np.array([r["doc_id"] for r in valid_rows], dtype=np.int64)
            mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float32, count=dim) for r in valid_rows])
            self._vec_ids = ids
            self._vec_matrix = mat
            self._vec_count = cnt
            self._vec_model = model
            self._vec_dim = dim
            return ids, mat
        finally:
            conn.close()

    def _fts_search(
        self,
        query: str,
        *,
        limit: int = 40,
        layer: str | None = None,
        operator: str | None = None,
        origin: str | None = None,
        bottleneck: str | None = None,
        evidence_min: str | None = None,
    ) -> dict[int, float]:
        tokens = tokenize_for_fts(query).split()
        if not tokens:
            return {}
        # Build safe FTS5 OR query (quoting every token)
        uniq_tokens = list(dict.fromkeys(tokens))[:18]
        fts_expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in uniq_tokens if t)
        if not fts_expr:
            return {}

        where = ["documents_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if layer:
            where.append("d.layer LIKE ?")
            params.append(f"{layer}%")
        if operator:
            where.append("(LOWER(d.operators) LIKE ? OR LOWER(d.file_path) LIKE ? OR LOWER(d.heading) LIKE ?)")
            op_l = f"%{operator.lower()}%"
            params.extend([op_l, op_l, op_l])
        if origin:
            where.append("d.origin = ?")
            params.append(origin)
        if bottleneck:
            where.append("LOWER(d.bottlenecks) LIKE ?")
            params.append(f"%{bottleneck.lower()}%")
        if evidence_min:
            allowed = {
                "tier4": ("tier4_measured_complete",),
                "tier3": ("tier4_measured_complete", "tier3_measured_partial"),
                "tier2": ("tier4_measured_complete", "tier3_measured_partial", "tier2_documented"),
            }.get(evidence_min.split("_")[0], ())
            if allowed:
                where.append(f"d.evidence_level IN ({','.join('?' for _ in allowed)})")
                params.extend(allowed)

        sql = f"""
            SELECT d.id, bm25(documents_fts, 3.0, 1.0, 2.5, 2.5) AS rank
            FROM documents_fts
            JOIN documents d ON d.id = documents_fts.rowid
            WHERE {' AND '.join(where)}
            ORDER BY rank
            LIMIT ?
        """
        params.append(limit)

        conn = get_connection(self.cfg.db_path)
        try:
            rows = conn.execute(sql, params).fetchall()
            if not rows:
                return {}
            # SQLite bm25() returns negative scores (more negative = better)
            raw = {r["id"]: -float(r["rank"]) for r in rows}
            mx = max(raw.values()) or 1.0
            return {doc_id: max(0.0, val / mx) for doc_id, val in raw.items()}
        except Exception:
            return {}
        finally:
            conn.close()

    def _vector_search(self, query: str, *, limit: int = 40) -> dict[int, float]:
        ids, mat = self._ensure_vectors()
        if mat.shape[0] == 0:
            return {}
        qvec = self.neural.embed_query(query, target_model=self._vec_model, target_dim=self._vec_dim)
        if float(np.linalg.norm(qvec)) < 1e-8 or qvec.shape[0] != mat.shape[1]:
            return {}
        sims = mat @ qvec
        k = min(limit, sims.shape[0])
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        out: dict[int, float] = {}
        for idx in top_idx:
            s = float(sims[idx])
            if s > 0.10:
                out[int(ids[idx])] = min(1.0, s)
        return out

    def _search_local(
        self,
        query: str,
        *,
        top: int = 8,
        layer: str | None = None,
        operator: str | None = None,
        origin: str | None = None,
        bottleneck: str | None = None,
        soc: str | None = None,
        cann_version: str | None = None,
        strict_compat: bool = False,
        evidence_min: str | None = None,
        max_chars: int = 1100,
    ) -> list[dict[str, Any]]:
        target_soc = soc or self.cfg.target_soc
        target_cann = cann_version or self.cfg.target_cann_version
        w = self.cfg.weights

        fts_scores = self._fts_search(
            query, limit=max(40, top * 5), layer=layer, operator=operator,
            origin=origin, bottleneck=bottleneck, evidence_min=evidence_min,
        )
        vec_scores = self._vector_search(query, limit=max(40, top * 5))
        cand_ids = list(set(fts_scores) | set(vec_scores))
        if not cand_ids:
            return []

        conn = get_connection(self.cfg.db_path)
        try:
            placeholders = ",".join("?" for _ in cand_ids)
            rows = conn.execute(f"SELECT * FROM documents WHERE id IN ({placeholders})", cand_ids).fetchall()
        finally:
            conn.close()

        ranked: list[dict[str, Any]] = []
        for r in rows:
            # Apply structured filters for vector-only candidates too
            if layer and not str(r["layer"]).startswith(layer):
                continue
            if origin and r["origin"] != origin:
                continue
            if operator:
                op_l = operator.lower()
                if op_l not in (r["operators"] or "").lower() and op_l not in (r["file_path"] or "").lower() and op_l not in (r["heading"] or "").lower():
                    continue
            if bottleneck and bottleneck.lower() not in (r["bottlenecks"] or "").lower():
                continue

            soc_vers = json.loads(r["soc_versions"] or "[]")
            cann_vers = json.loads(r["cann_versions"] or "[]")
            compat, compat_note = compute_compat_score(
                r["soc_family"] or "generic", soc_vers,
                r["cann_major"] or "generic", cann_vers,
                target_soc, target_cann,
                strict_compat=strict_compat,
            )
            if compat < 0:
                continue

            bm25_s = fts_scores.get(r["id"], 0.0)
            vec_s = vec_scores.get(r["id"], 0.0)
            ev_level = r["evidence_level"] or "tier2_documented"
            ev_s = EVIDENCE_BONUS.get(ev_level, 0.5)
            type_mult = SOURCE_TYPE_MULT.get(r["source_type"], 1.0)

            score = (
                bm25_s * (w["lexical_bm25"] + 0.15)
                + vec_s * w["semantic_vector"]
                + ev_s * w["evidence_quality"]
                + compat * w["hardware_compat"]
            ) * type_mult

            ranked.append({
                "origin": r["origin"],
                "layer": r["layer"],
                "handle": r["file_path"],
                "url": r["url"] or "",
                "heading": r["heading"],
                "line": r["line_start"],
                "score": round(score, 4),
                "signals": {"bm25": round(bm25_s, 3), "vector": round(vec_s, 3), "compat": compat, "evidence": ev_s},
                "compat_note": compat_note,
                "evidence_level": ev_level,
                "source_type": r["source_type"],
                "operators": json.loads(r["operators"] or "[]"),
                "apis": json.loads(r["apis"] or "[]")[:10],
                "excerpt": make_excerpt(r["text"], query, max_chars),
            })

        ranked.sort(key=lambda x: -x["score"])
        # Deduplicate multiple chunks from the same file (keep top 2 per file)
        per_file: dict[str, int] = {}
        deduped: list[dict[str, Any]] = []
        for item in ranked:
            h = item["handle"]
            if per_file.get(h, 0) >= 2:
                continue
            per_file[h] = per_file.get(h, 0) + 1
            deduped.append(item)
            if len(deduped) >= top:
                break
        return deduped

    def _search_zmd(
        self,
        query: str,
        *,
        limit: int = 6,
        match: str = "text",
        source: str | None = None,
        domain: str | None = None,
        technology: str | None = None,
        card_type: str | None = None,
        platform: str | None = None,
        deep: bool = False,
        soc: str | None = None,
        cann_version: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.cfg.zmd_enabled:
            return []
        resp = self.zmd.search(
            query=query,
            match=match,
            source=source,
            domain=domain,
            technology=technology,
            card_type=card_type,
            platform=platform,
            limit=limit,
            deep=deep,
            snippets=True,
        )
        raw_results = resp.get("results") or []
        if not raw_results:
            return []

        target_soc = soc or self.cfg.target_soc
        target_cann = cann_version or self.cfg.target_cann_version
        max_zmd = max((float(r.get("score") or 1.0) for r in raw_results), default=1.0) or 1.0
        w = self.cfg.weights

        out: list[dict[str, Any]] = []
        for r in raw_results:
            z_norm = float(r.get("score") or 0.0) / max_zmd
            platforms = r.get("platforms") or []
            doc_soc_fam = "generic"
            for p in platforms:
                nf = _normalize_soc_family(str(p))
                if nf != str(p):
                    doc_soc_fam = nf
                    break
            compat, compat_note = compute_compat_score(
                doc_soc_fam, [str(p) for p in platforms], "generic", [], target_soc, target_cann
            )
            ctype = str(r.get("type") or "Doc")
            ev_level = "tier2_documented" if ctype in {"API", "Optimization", "Runbook", "Guide", "Operator"} else "tier1_source_only"
            ev_s = EVIDENCE_BONUS[ev_level]
            # Weighted score calibrated to sit side-by-side with local results
            score = (
                z_norm * (w["lexical_bm25"] + w["zmd_remote"])
                + ev_s * w["evidence_quality"]
                + compat * w["hardware_compat"]
            ) * SOURCE_TYPE_MULT.get(f"zmd_{ctype.lower()}", 1.05)

            path = r.get("path", "")
            snippet = r.get("snippet") or r.get("description") or ""
            out.append({
                "origin": "zmd",
                "layer": f"zmd:{r.get('source', 'wiki')}",
                "handle": f"zmd:{path}",
                "url": r.get("content_url") or f"{self.cfg.zmd_base_url}/kb/{path}.md",
                "heading": r.get("title") or path,
                "line": 1,
                "score": round(score, 4),
                "signals": {"zmd_norm": round(z_norm, 3), "compat": compat, "evidence": ev_s},
                "compat_note": compat_note,
                "evidence_level": ev_level,
                "source_type": f"zmd_{ctype.lower()}",
                "operators": [],
                "apis": [],
                "tags": r.get("tags") or [],
                "excerpt": snippet[:1000],
            })
        return out

    def hybrid_search(
        self,
        query: str,
        *,
        top: int = 10,
        include_zmd: bool = True,
        include_code_graph: bool = False,
        match: str = "text",
        layer: str | None = None,
        operator: str | None = None,
        bottleneck: str | None = None,
        soc: str | None = None,
        cann_version: str | None = None,
        strict_compat: bool = False,
        evidence_min: str | None = None,
        zmd_source: str | None = None,
        zmd_domain: str | None = None,
        zmd_technology: str | None = None,
        zmd_type: str | None = None,
        zmd_deep: bool = False,
        max_chars: int = 1000,
    ) -> dict[str, Any]:
        """Run local BM25+Vector+Structured search and ZMD Wiki 30-KB search in parallel, then fuse & rerank."""
        use_zmd = include_zmd and self.cfg.zmd_enabled and not (layer and not layer.startswith("zmd"))

        with ThreadPoolExecutor(max_workers=3) as pool:
            fut_local = pool.submit(
                self._search_local,
                query,
                top=top,
                layer=layer,
                operator=operator,
                bottleneck=bottleneck,
                soc=soc,
                cann_version=cann_version,
                strict_compat=strict_compat,
                evidence_min=evidence_min,
                max_chars=max_chars,
            )
            fut_zmd = (
                pool.submit(
                    self._search_zmd,
                    query,
                    limit=max(4, top // 2 + 2),
                    match=match,
                    source=zmd_source,
                    domain=zmd_domain,
                    technology=zmd_technology,
                    card_type=zmd_type,
                    deep=zmd_deep,
                    soc=soc,
                    cann_version=cann_version,
                )
                if use_zmd
                else None
            )
            fut_graph = (
                pool.submit(query_code_graph, self.cfg.db_path, query, operator=operator, limit=6)
                if include_code_graph
                else None
            )

            local_hits = fut_local.result()
            zmd_hits = fut_zmd.result() if fut_zmd else []
            graph_hits = fut_graph.result() if fut_graph else []

        # Deduplicate ZMD cards that were already cached into local documents
        seen_handles = {h["handle"] for h in local_hits}
        merged = list(local_hits)
        for zh in zmd_hits:
            if zh["handle"] not in seen_handles:
                seen_handles.add(zh["handle"])
                merged.append(zh)

        merged.sort(key=lambda x: -x["score"])

        # Cross-Encoder Neural Reranking on top candidates (blended cleanly with compatibility + evidence score!)
        rerank_pool = merged[: min(len(merged), max(12, top * 2))]
        if len(rerank_pool) > 1:
            passages = [f"{item['heading']}\n{item['excerpt'][:650]}" for item in rerank_pool]
            ce_scores = self.neural.rerank(query, passages)
            if ce_scores and len(ce_scores) == len(rerank_pool):
                for item, ce in zip(rerank_pool, ce_scores):
                    item["signals"]["cross_encoder"] = round(ce, 3)
                    # Blend 70% multi-signal compat/evidence/RRF + 30% neural cross-encoder
                    item["score"] = round(item["score"] * 0.72 + ce * 0.35, 4)
                rerank_pool.sort(key=lambda x: -x["score"])

        final_hits = rerank_pool[:top]

        return {
            "query": query,
            "target_env": {"soc": soc or self.cfg.target_soc, "cann_version": cann_version or self.cfg.target_cann_version},
            "neural_backends": {"embed": self._vec_model or self.neural.embed_model_id, "rerank": self.neural.rerank_model_id},
            "counts": {"returned": len(final_hits), "local_candidates": len(local_hits), "zmd_candidates": len(zmd_hits), "code_graph_nodes": len(graph_hits)},
            "results": final_hits,
            "code_graph": graph_hits,
        }
