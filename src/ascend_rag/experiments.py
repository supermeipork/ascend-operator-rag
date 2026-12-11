"""Structured Experiment Memory Engine — records, queries, compares experiments and maintains a Per-Case Champion Leaderboard."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from .config import RAGConfig
from .db import get_connection, tokenize_for_fts
from .embeddings import NeuralEngine


def record_experiment(
    cfg: RAGConfig,
    *,
    operator: str,
    hypothesis: str,
    modification: str = "",
    status: str = "recorded",
    experiment_id: str | None = None,
    git_commit: str = "",
    parent_commit: str = "",
    git_diff: str = "",
    technique: list[str] | str | None = None,
    soc: str | None = None,
    cann_version: str | None = None,
    dtype: str = "",
    shape_summary: str = "",
    correctness: str = "unknown",
    baseline_us: float | None = None,
    candidate_us: float | None = None,
    speedup: float | None = None,
    failure_reason: str = "",
    bottleneck: str = "",
    profiling: dict[str, Any] | None = None,
    per_shape_results: list[dict[str, Any]] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Persist a structured optimization experiment and mirror it into unified FTS5 + Vector index."""
    exp_id = experiment_id or f"EXP-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    soc_val = soc or cfg.target_soc
    cann_val = cann_version or cfg.target_cann_version
    tech_list = [technique] if isinstance(technique, str) else list(technique or [])

    if speedup is None and baseline_us and candidate_us and candidate_us > 0:
        speedup = round(baseline_us / candidate_us, 4)

    # Infer aggregate latency from per_shape_results if not explicitly provided
    if per_shape_results:
        b_vals = [float(r["baseline_us"]) for r in per_shape_results if r.get("baseline_us") is not None]
        c_vals = [float(r["candidate_us"]) for r in per_shape_results if r.get("candidate_us") is not None]
        if baseline_us is None and b_vals:
            baseline_us = round(sum(b_vals) / len(b_vals), 4)
        if candidate_us is None and c_vals:
            candidate_us = round(sum(c_vals) / len(c_vals), 4)
        if speedup is None and baseline_us and candidate_us and candidate_us > 0:
            speedup = round(baseline_us / candidate_us, 4)
        if not shape_summary:
            shape_summary = f"{len(per_shape_results)} shapes"

    conn = get_connection(cfg.db_path)
    try:
        conn.execute(
            """
            INSERT INTO experiments(
                experiment_id, operator, git_commit, parent_commit, git_diff,
                hypothesis, modification, technique, soc, cann_version, dtype, shape_summary,
                correctness, baseline_us, candidate_us, speedup, status, failure_reason,
                bottleneck, profiling_json, source_origin, notes
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'live', ?)
            ON CONFLICT(experiment_id) DO UPDATE SET
                git_commit=excluded.git_commit, parent_commit=excluded.parent_commit,
                git_diff=excluded.git_diff, hypothesis=excluded.hypothesis,
                modification=excluded.modification, technique=excluded.technique,
                correctness=excluded.correctness, baseline_us=excluded.baseline_us,
                candidate_us=excluded.candidate_us, speedup=excluded.speedup,
                status=excluded.status, failure_reason=excluded.failure_reason,
                bottleneck=excluded.bottleneck, profiling_json=excluded.profiling_json, notes=excluded.notes
            """,
            (
                exp_id, operator, git_commit, parent_commit, git_diff,
                hypothesis, modification, json.dumps(tech_list, ensure_ascii=False),
                soc_val, cann_val, dtype, shape_summary,
                correctness, baseline_us, candidate_us, speedup, status, failure_reason,
                bottleneck, json.dumps(profiling or {}, ensure_ascii=False), notes,
            ),
        )

        shape_count = 0
        for row in per_shape_results or []:
            cname = str(row.get("case_name") or row.get("case") or f"case_{shape_count:02d}")
            b_us = row.get("baseline_us")
            c_us = row.get("candidate_us")
            spd = row.get("speedup")
            if spd is None and b_us and c_us and float(c_us) > 0:
                spd = round(float(b_us) / float(c_us), 4)
            r_min = row.get("roofline_min_us")
            r_eff = row.get("roofline_efficiency_pct")
            if r_eff is None and r_min and c_us and float(c_us) > 0:
                r_eff = round(min(100.0, (float(r_min) / float(c_us)) * 100.0), 2)
            conn.execute(
                """
                INSERT INTO experiment_shapes(
                    experiment_id, case_name, shape, dtype, baseline_us, candidate_us,
                    speedup, roofline_min_us, roofline_efficiency_pct, correctness, bottleneck, notes
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id, case_name) DO UPDATE SET
                    shape=excluded.shape, dtype=excluded.dtype, baseline_us=excluded.baseline_us,
                    candidate_us=excluded.candidate_us, speedup=excluded.speedup,
                    roofline_min_us=excluded.roofline_min_us, roofline_efficiency_pct=excluded.roofline_efficiency_pct,
                    correctness=excluded.correctness, bottleneck=excluded.bottleneck, notes=excluded.notes
                """,
                (
                    exp_id, cname, str(row.get("shape", "")), str(row.get("dtype", dtype)),
                    b_us, c_us, spd, r_min, r_eff,
                    str(row.get("correctness", correctness)),
                    str(row.get("bottleneck", bottleneck)),
                    str(row.get("notes", "")),
                ),
            )
            shape_count += 1

        # Also mirror into unified documents table so normal hybrid search surfaces live experiments!
        summary_md = (
            f"# Experiment {exp_id} [{status.upper()}] — {operator}\n"
            f"- Hardware: {soc_val} | CANN: {cann_val} | dtype: {dtype or 'N/A'} | Shapes: {shape_summary}\n"
            f"- Commit: {git_commit} (parent: {parent_commit}) | Correctness: {correctness}\n"
            f"- Latency: baseline={baseline_us} us -> candidate={candidate_us} us (speedup={speedup}x)\n"
            f"- Bottleneck: {bottleneck or 'N/A'} | Techniques: {', '.join(tech_list)}\n"
            f"- Hypothesis: {hypothesis}\n"
            f"- Modification: {modification}\n"
            + (f"- Failure/Rollback Reason: {failure_reason}\n" if failure_reason else "")
            + (f"- Notes: {notes}\n" if notes else "")
        )
        doc_key = f"exp:{exp_id}"
        soc_fam = "Ascend910B" if "910B" in soc_val.upper() else ("Ascend910C" if "910C" in soc_val.upper() else "generic")
        ev_level = "tier4_measured_complete" if candidate_us is not None else "tier3_measured_partial"
        cur = conn.execute(
            """
            INSERT INTO documents(
                doc_key, origin, source_id, source_type, layer, file_path, abs_path, url,
                heading, line_start, text, tokenized,
                soc_versions, soc_family, cann_versions, cann_major,
                operators, apis, bottlenecks, evidence_level, verification_status, metadata_json
            ) VALUES(?, 'experiment', ?, 'experiment_record', 'experiments', ?, '', '', ?, 1, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?)
            ON CONFLICT(doc_key) DO UPDATE SET
                heading=excluded.heading, text=excluded.text, tokenized=excluded.tokenized,
                evidence_level=excluded.evidence_level, updated_at=CURRENT_TIMESTAMP
            RETURNING id
            """,
            (
                doc_key, exp_id, f"experiments/{exp_id}",
                f"{exp_id} [{status}] {operator}: {hypothesis[:80]}",
                summary_md, tokenize_for_fts(summary_md),
                json.dumps([soc_val], ensure_ascii=False), soc_fam,
                json.dumps([cann_val], ensure_ascii=False), cann_val.split(".", 1)[0],
                json.dumps([operator], ensure_ascii=False),
                json.dumps([bottleneck] if bottleneck else [], ensure_ascii=False),
                ev_level, status,
                json.dumps({"experiment_id": exp_id, "status": status, "speedup": speedup}, ensure_ascii=False),
            ),
        )
        doc_id = cur.fetchone()[0]
        # Match existing vector table model & dim so mixed dimensions never occur
        existing = conn.execute("SELECT dim, model FROM doc_vectors LIMIT 1").fetchone()
        ne = NeuralEngine(cfg)
        if existing:
            vec = ne.embed_query(summary_md, target_model=existing["model"], target_dim=existing["dim"])
            vdim, vmod = int(existing["dim"]), str(existing["model"])
        else:
            arr, vmod = ne.embed_texts([summary_md], batch_size=1)
            vec, vdim = arr[0], int(arr.shape[1])
        conn.execute(
            "INSERT INTO doc_vectors(doc_id, dim, model, vec) VALUES(?, ?, ?, ?) "
            "ON CONFLICT(doc_id) DO UPDATE SET dim=excluded.dim, model=excluded.model, vec=excluded.vec",
            (doc_id, vdim, vmod, vec.astype("float32").tobytes()),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "experiment_id": exp_id,
        "operator": operator,
        "status": status,
        "soc": soc_val,
        "cann_version": cann_val,
        "baseline_us": baseline_us,
        "candidate_us": candidate_us,
        "speedup": speedup,
        "shapes_recorded": shape_count,
    }


def query_experiments(
    cfg: RAGConfig,
    *,
    operator: str | None = None,
    status: str | None = None,
    soc: str | None = None,
    cann_version: str | None = None,
    technique: str | None = None,
    query: str | None = None,
    source_origin: str | None = None,
    include_shapes: bool = False,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Query past successful, failed, and rolled-back experiments with structured filters."""
    conn = get_connection(cfg.db_path)
    try:
        where = []
        params: list[Any] = []
        if operator:
            where.append("LOWER(operator) LIKE ?")
            params.append(f"%{operator.lower()}%")
        if status:
            where.append("LOWER(status) = ?")
            params.append(status.lower())
        if soc:
            where.append("LOWER(soc) LIKE ?")
            params.append(f"%{soc.lower().replace('ascend', '')}%")
        if cann_version:
            where.append("cann_version LIKE ?")
            params.append(f"{cann_version.split('.')[0]}%")
        if technique:
            where.append("(LOWER(technique) LIKE ? OR LOWER(modification) LIKE ? OR LOWER(hypothesis) LIKE ?)")
            tl = f"%{technique.lower()}%"
            params.extend([tl, tl, tl])
        if query:
            ql = f"%{query.lower()}%"
            where.append("(LOWER(hypothesis) LIKE ? OR LOWER(modification) LIKE ? OR LOWER(failure_reason) LIKE ? OR LOWER(notes) LIKE ?)")
            params.extend([ql, ql, ql, ql])
        if source_origin:
            where.append("source_origin = ?")
            params.append(source_origin)

        sql = "SELECT * FROM experiments"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY CASE source_origin WHEN 'live' THEN 0 ELSE 1 END, created_at DESC LIMIT ?"
        params.append(limit)

        rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            item = {
                "experiment_id": r["experiment_id"],
                "operator": r["operator"],
                "status": r["status"],
                "soc": r["soc"],
                "cann_version": r["cann_version"],
                "git_commit": r["git_commit"],
                "parent_commit": r["parent_commit"],
                "hypothesis": r["hypothesis"],
                "modification": r["modification"],
                "technique": json.loads(r["technique"] or "[]"),
                "correctness": r["correctness"],
                "baseline_us": r["baseline_us"],
                "candidate_us": r["candidate_us"],
                "speedup": r["speedup"],
                "bottleneck": r["bottleneck"],
                "failure_reason": r["failure_reason"],
                "source_origin": r["source_origin"],
                "shape_summary": r["shape_summary"],
                "created_at": r["created_at"],
            }
            if include_shapes:
                srows = conn.execute(
                    "SELECT case_name, shape, dtype, baseline_us, candidate_us, speedup, roofline_min_us, roofline_efficiency_pct, correctness, bottleneck "
                    "FROM experiment_shapes WHERE experiment_id=? ORDER BY case_name LIMIT 100",
                    (r["experiment_id"],),
                ).fetchall()
                item["shapes"] = [dict(sr) for sr in srows]
            out.append(item)
        return out
    finally:
        conn.close()


def compare_experiments(cfg: RAGConfig, exp_a: str, exp_b: str) -> dict[str, Any]:
    """Compare two experiments (or git commits) side-by-side, including per-shape regressions & wins."""
    conn = get_connection(cfg.db_path)
    try:
        def _find(ref: str):
            row = conn.execute("SELECT * FROM experiments WHERE experiment_id=? OR git_commit=? ORDER BY created_at DESC LIMIT 1", (ref, ref)).fetchone()
            return dict(row) if row else None

        a = _find(exp_a)
        b = _find(exp_b)
        if not a:
            return {"error": f"Experiment/commit not found: {exp_a}"}
        if not b:
            return {"error": f"Experiment/commit not found: {exp_b}"}

        shapes_a = {
            r["case_name"]: dict(r)
            for r in conn.execute("SELECT * FROM experiment_shapes WHERE experiment_id=?", (a["experiment_id"],)).fetchall()
        }
        shapes_b = {
            r["case_name"]: dict(r)
            for r in conn.execute("SELECT * FROM experiment_shapes WHERE experiment_id=?", (b["experiment_id"],)).fetchall()
        }

        all_cases = sorted(set(shapes_a) | set(shapes_b))
        diffs = []
        improved = regressed = unchanged = 0
        for c in all_cases:
            sa = shapes_a.get(c, {})
            sb = shapes_b.get(c, {})
            la = sa.get("candidate_us") or sa.get("baseline_us")
            lb = sb.get("candidate_us") or sb.get("baseline_us")
            ratio = round(la / lb, 4) if (la and lb and lb > 0) else None
            delta_pct = round(((la - lb) / la) * 100.0, 2) if (la and lb and la > 0) else None
            verdict = "unknown"
            if ratio is not None:
                if ratio >= 1.02:
                    verdict = "improved"
                    improved += 1
                elif ratio <= 0.98:
                    verdict = "regressed"
                    regressed += 1
                else:
                    verdict = "neutral"
                    unchanged += 1
            diffs.append({
                "case_name": c,
                "a_us": la,
                "b_us": lb,
                "b_vs_a_speedup": ratio,
                "latency_reduction_pct": delta_pct,
                "verdict": verdict,
            })

        return {
            "exp_a": {"experiment_id": a["experiment_id"], "operator": a["operator"], "status": a["status"], "candidate_us": a["candidate_us"], "git_commit": a["git_commit"]},
            "exp_b": {"experiment_id": b["experiment_id"], "operator": b["operator"], "status": b["status"], "candidate_us": b["candidate_us"], "git_commit": b["git_commit"]},
            "summary": {
                "total_cases_compared": len(all_cases),
                "improved": improved,
                "regressed": regressed,
                "neutral": unchanged,
                "top_wins": sorted([d for d in diffs if d["b_vs_a_speedup"]], key=lambda x: -x["b_vs_a_speedup"])[:5],
                "top_regressions": sorted([d for d in diffs if d["b_vs_a_speedup"]], key=lambda x: x["b_vs_a_speedup"])[:5],
            },
            "per_case": diffs,
        }
    finally:
        conn.close()


def get_case_leaderboard(cfg: RAGConfig, operator: str, *, soc: str | None = None, limit: int = 60) -> dict[str, Any]:
    """Return the Per-Case Champion Leaderboard (best recorded latency + roofline gap per test case)."""
    conn = get_connection(cfg.db_path)
    try:
        params: list[Any] = [f"%{operator.lower()}%"]
        soc_filter = ""
        if soc:
            soc_filter = " AND LOWER(e.soc) LIKE ?"
            params.append(f"%{soc.lower().replace('ascend', '')}%")
        rows = conn.execute(
            f"""
            SELECT s.case_name, s.shape, s.dtype, s.baseline_us, s.candidate_us, s.speedup,
                   s.roofline_min_us, s.roofline_efficiency_pct, s.bottleneck,
                   e.experiment_id, e.git_commit, e.modification, e.soc, e.source_origin
            FROM experiment_shapes s
            JOIN experiments e ON e.experiment_id = s.experiment_id
            WHERE LOWER(e.operator) LIKE ? AND s.candidate_us IS NOT NULL
              AND LOWER(s.correctness) NOT IN ('fail', 'failed')
              {soc_filter}
            ORDER BY s.case_name, s.candidate_us ASC
            """,
            params,
        ).fetchall()

        champions: dict[str, dict[str, Any]] = {}
        for r in rows:
            cn = r["case_name"]
            if cn not in champions:
                champions[cn] = dict(r)

        board = list(champions.values())
        # Sort by biggest optimization headroom first (lowest roofline efficiency, or slowest)
        board.sort(key=lambda x: (x["roofline_efficiency_pct"] if x["roofline_efficiency_pct"] is not None else 999.0, -(x["candidate_us"] or 0.0)))
        return {
            "operator": operator,
            "total_cases": len(board),
            "champions": board[:limit],
        }
    finally:
        conn.close()
