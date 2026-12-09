"""First-Principles Hardware-State-Vector -> Zero-Noise Decision Brief Synthesizer.

Implements all 6 First-Principles Laws in a single high-density entry point (~2k-3.5k tokens):
  1. Physical Anchor (Empirically calibrated 910B4 Size-Aware Roofline & Critical Path)
  2. Anti-Retrieval Tabu List (Failed & Rolled-Back experiments — DO NOT REPEAT)
  3. Per-Case Champion & Headroom Status
  4. State-Matched Causal Rules & Cross-Operator Motif Transfer
  5. Tier-5 Ground-Truth CANN 9.2.1 Header Signatures & Ascend910B4.ini Intrinsic Dtype Guardrails
  6. Prioritized Executable Hypotheses
"""
from __future__ import annotations

import json
from typing import Any

from .config import RAGConfig
from .db import get_connection
from .experiments import get_case_leaderboard, query_experiments
from .profiler import analyze_msprof
from .rules import infer_motif, match_causal_rules


def lookup_tier5_header_truth(
    cfg: RAGConfig,
    api_names: list[str],
    *,
    limit_per_api: int = 2,
) -> list[dict[str, Any]]:
    """Query Tier-5 CANN 9.2.1 real header declarations & Ascend910B4.ini intrinsic dtypes."""
    if not api_names:
        return []
    conn = get_connection(cfg.db_path)
    out: list[dict[str, Any]] = []
    seen = set()
    try:
        for name in api_names[:10]:
            rows = conn.execute(
                """
                SELECT name, kind, cann_version, soc, header_path, line_num, signature, doc
                FROM cann_api_truth
                WHERE LOWER(name) = LOWER(?)
                ORDER BY CASE kind WHEN 'struct' THEN 0 WHEN 'api' THEN 1 WHEN 'intrinsic_dtype' THEN 2 ELSE 3 END, id
                LIMIT ?
                """,
                (name, limit_per_api),
            ).fetchall()
            if not rows:
                rows = conn.execute(
                    """
                    SELECT name, kind, cann_version, soc, header_path, line_num, signature, doc
                    FROM cann_api_truth
                    WHERE LOWER(name) LIKE ?
                    ORDER BY LENGTH(name), id LIMIT ?
                    """,
                    (f"%{name.lower()}%", limit_per_api),
                ).fetchall()
            for r in rows:
                k = (r["name"], r["signature"][:80])
                if k in seen:
                    continue
                seen.add(k)
                out.append(dict(r))
    finally:
        conn.close()
    return out


def build_optimization_brief(
    cfg: RAGConfig,
    retriever: Any,
    *,
    operator: str,
    case_name: str = "",
    shape: str = "",
    dtype: str = "fp16",
    motif: str | None = None,
    soc: str | None = None,
    cann_version: str | None = None,
    actual_us: float | None = None,
    read_bytes: int | None = None,
    write_bytes: int | None = None,
    flops: float | None = None,
    compute_unit: str = "vector",
    cache_mode: str = "cold_l2",
    msprof_metrics: dict[str, Any] | None = None,
    msprof_path: str | None = None,
    relevant_apis: list[str] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Synthesize a compressed, high-signal, zero-noise Optimization Decision Brief from Hardware State Vector."""
    target_soc = soc or cfg.target_soc
    target_cann = cann_version or cfg.target_cann_version
    resolved_motif = motif or infer_motif(operator, f"{shape} {notes}")

    # 1. Physical Anchor (Empirically calibrated Size-Aware Roofline + Bottleneck Diagnosis)
    prof = analyze_msprof(
        cfg,
        operator=operator,
        case_name=case_name,
        soc=target_soc,
        cann_version=target_cann,
        actual_us=actual_us,
        read_bytes=read_bytes,
        write_bytes=write_bytes,
        flops=flops,
        compute_unit=compute_unit,
        dtype=dtype,
        cache_mode=cache_mode,
        metrics=msprof_metrics,
        msprof_path=msprof_path,
        save_report=False,
    )
    primary_bn = prof["diagnosis"]["primary_bottleneck"]
    secondary_bns = prof["diagnosis"]["secondary_bottlenecks"]

    # 2. Anti-Retrieval Tabu List (Failed / Rolled-back experiments — DO NOT REPEAT!)
    failed_exps = query_experiments(cfg, operator=operator, status="failed", limit=5)
    rolled_exps = query_experiments(cfg, operator=operator, status="rolled_back", limit=5)
    tabu_list = [
        {
            "experiment_id": e["experiment_id"],
            "status": e["status"],
            "modification": e["modification"],
            "hypothesis": e["hypothesis"],
            "baseline_us": e["baseline_us"],
            "candidate_us": e["candidate_us"],
            "failure_reason": e["failure_reason"] or "performance regression or correctness failure",
        }
        for e in (failed_exps + rolled_exps)[:6]
    ]

    # 3. Per-Case Champion & Wins Context
    wins = query_experiments(cfg, operator=operator, status="success", limit=4)
    leaderboard = get_case_leaderboard(cfg, operator, soc=target_soc, limit=10)
    current_case_champ = next((c for c in leaderboard["champions"] if case_name and c["case_name"] == case_name), None)

    # 4. State-Matched Causal Rules & Cross-Operator Motif Transfer
    state_query = f"{operator} {resolved_motif} {primary_bn} {' '.join(secondary_bns)} {dtype} {notes}"
    matched_rules = match_causal_rules(
        cfg,
        motif=resolved_motif,
        bottleneck=primary_bn,
        query=state_query,
        soc_family=cfg.target_soc_family,
        limit=6,
    )

    # 5. Tier-5 Ground-Truth CANN 9.2.1 Header Guardrails
    api_set: list[str] = list(relevant_apis or [])
    for rule in matched_rules[:4]:
        for api in rule.get("api_guardrails", []):
            if api not in api_set:
                api_set.append(api)
    if not api_set:
        api_set = ["DataCopy", "DataCopyPad", "DataCopyExtParams", "SetFlag", "WaitFlag"]
    header_truth = lookup_tier5_header_truth(cfg, api_set[:8], limit_per_api=2)

    # 6. Top 3 High-Evidence Supporting Docs (tightly filtered, no noisy chat logs)
    evidence_hits = retriever.hybrid_search(
        f"{operator} {primary_bn} {resolved_motif} {notes}".strip(),
        top=3,
        include_zmd=True,
        bottleneck=primary_bn if primary_bn in {"memory_bound", "scalar_overhead", "pipeline_bubble", "load_imbalance", "bank_conflict"} else None,
        soc=target_soc,
        cann_version=target_cann,
        evidence_min="tier2",
        max_chars=500,
    )["results"]

    # 7. Prioritized Executable Hypotheses
    hypotheses: list[dict[str, Any]] = []
    for idx, rule in enumerate(matched_rules[:3], 1):
        hypotheses.append({
            "priority": idx,
            "rule_id": rule["rule_id"],
            "title": rule["title"],
            "action": rule["action"],
            "pitfall_guardrail": rule["pitfall"],
            "expected_effect": rule["expected_effect"],
            "source_motif": rule["motif"],
            "cross_operator_transfer": rule["motif"] == resolved_motif and operator.lower() not in rule["title"].lower(),
        })

    return {
        "brief_type": "operator_optimization_decision_brief_v2",
        "state_vector": {
            "operator": operator,
            "case_name": case_name,
            "shape": shape,
            "dtype": dtype,
            "motif": resolved_motif,
            "soc": target_soc,
            "cann_version": target_cann,
            "cache_mode": cache_mode,
        },
        "physical_anchor": {
            "roofline": prof["roofline"],
            "hardware_limits": prof["hardware_limits"],
            "primary_bottleneck": primary_bn,
            "secondary_bottlenecks": secondary_bns,
            "diagnosis_summary": prof["diagnosis"]["summary"],
            "silicon_alerts": prof["diagnosis"]["silicon_alerts"],
        },
        "tabu_list_do_not_repeat": tabu_list,
        "champion_context": {
            "current_case_champion": current_case_champ,
            "recent_successful_experiments": [
                {"id": w["experiment_id"], "modification": w["modification"], "speedup": w["speedup"], "candidate_us": w["candidate_us"]}
                for w in wins[:3]
            ],
        },
        "matched_causal_rules": matched_rules,
        "tier5_cann_header_guardrails": header_truth,
        "supporting_evidence": [
            {"handle": e["handle"], "heading": e["heading"], "evidence_level": e["evidence_level"], "compat": e["compat_note"], "excerpt": e["excerpt"]}
            for e in evidence_hits
        ],
        "prioritized_hypotheses": hypotheses,
    }


def format_brief_markdown(brief: dict[str, Any]) -> str:
    """Format Decision Brief into ultra-dense, zero-noise Markdown (~2k tokens) ideal for Flash & Pro models."""
    sv = brief["state_vector"]
    pa = brief["physical_anchor"]
    rf = pa["roofline"]
    hw = pa["hardware_limits"]
    lines = [
        f"# Optimization Decision Brief — `{sv['operator']}` ({sv['case_name'] or 'all'})",
        f"- **State**: SoC=`{sv['soc']}` | CANN=`{sv['cann_version']}` | Motif=`{sv['motif']}` | Shape=`{sv['shape'] or 'N/A'}` | dtype=`{sv['dtype']}` | Cache=`{sv['cache_mode']}`",
        "",
        "## 1. Physical Anchor (Empirically Calibrated 910B4 Roofline)",
        f"- Actual: **`{rf['actual_us']} us`** | Empirical Lower Bound $T_{{\\min}}$: **`{rf['roofline_min_us']} us`** | Efficiency: **`{rf['roofline_efficiency_pct']}%`** | Headroom: `{rf['headroom_us']} us` | Priority: **`{rf['optimization_priority']}`**",
        f"- Achieved BW: `{rf['achieved_bandwidth_gbs']} GB/s` vs Size-Aware Achievable: `{hw['size_aware_achievable_gbs'] or hw['aicore_hbm_effective_gbs']} GB/s` ({rf['bandwidth_efficiency_pct']}%) | UB=`{hw['ub_kb']}KB` | 40 AIV | BankGroup=`{hw['bank_group_stride_bytes']}B`",
        f"- Primary Bottleneck: **`{pa['primary_bottleneck']}`** (Secondary: `{', '.join(pa['secondary_bottlenecks']) or 'none'}`) — {pa['diagnosis_summary']}",
    ]
    for alert in pa.get("silicon_alerts") or []:
        lines.append(f"- **[SILICON ALERT]** {alert}")

    lines.append("\n## 2. Tabu List — DO NOT REPEAT (Historical Failures / Rollbacks)")
    if brief["tabu_list_do_not_repeat"]:
        for t in brief["tabu_list_do_not_repeat"]:
            lines.append(f"- `{t['experiment_id']}` [{t['status']}]: {t['modification']} ({t['baseline_us']}us -> {t['candidate_us']}us) | Reason: **{t['failure_reason']}**")
    else:
        lines.append("- (No failed/rolled-back experiments recorded yet for this operator — remember to call `record_experiment` after every attempt!)")

    lines.append("\n## 3. Prioritized Executable Hypotheses (State & Cross-Operator Motif Transfer)")
    for h in brief["prioritized_hypotheses"]:
        xfer = " [Cross-Op Motif Transfer]" if h.get("cross_operator_transfer") else ""
        lines.append(f"### P{h['priority']}. {h['title']}{xfer} (`{h['rule_id']}`)")
        lines.append(f"- **Action**: {h['action']}")
        if h.get("pitfall_guardrail"):
            lines.append(f"- **Guardrail / Pitfall**: {h['pitfall_guardrail']}")
        if h.get("expected_effect"):
            lines.append(f"- **Expected Effect**: {h['expected_effect']}")

    if brief["tier5_cann_header_guardrails"]:
        lines.append("\n## 4. Tier-5 Ground-Truth CANN 9.2.1 Header Guardrails")
        for g in brief["tier5_cann_header_guardrails"][:8]:
            loc = f"{g['header_path']}:{g['line_num']}" if g.get("header_path") else "Ascend910B4.ini"
            lines.append(f"- **`{g['name']}`** (`{g['kind']}` @ `{loc}`): `{g['signature'][:220]}`")

    if brief["supporting_evidence"]:
        lines.append("\n## 5. High-Confidence Supporting Handles (call `read_document` if full source needed)")
        for e in brief["supporting_evidence"]:
            lines.append(f"- `{e['handle']}` [{e['evidence_level']} | {e['compat']}]: {e['heading']}")

    return "\n".join(lines)
