#!/usr/bin/env python3
"""Mandatory Closed-Loop 50-Case Operator Optimization Harness.

Welds Ascend Operator Intelligence RAG directly into the optimization loop so fast models
(like deepseek-v4.1-flash-1017 in DSH or Pi) NEVER forget failed attempts, NEVER skip Roofline,
and ALWAYS receive a Zero-Noise Decision Brief for the #1 highest-headroom case.

Subcommands:
  init-cases   Load 50 eval cases (JSON), compute 910B4 Empirical Roofline Priority Table, seed baseline in RAG.
  run-round    Audit kernel -> capture git commit/diff -> run correctness & benchmark -> parse msprof op 8-CSV dir
               -> auto-record experiment (auto-tagging failed/rolled_back) -> print next-round Decision Brief!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ascend_rag.config import load_config  # noqa: E402
from ascend_rag.profiler import analyze_msprof  # noqa: E402
from ascend_rag.service import AscendRAGService, format_as_markdown  # noqa: E402


def _git_info(repo_dir: str | None) -> tuple[str, str, str]:
    if not repo_dir:
        return "", "", ""
    try:
        commit = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        parent = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "--short", "HEAD~1"], text=True, stderr=subprocess.DEVNULL).strip()
        diff = subprocess.check_output(["git", "-C", repo_dir, "diff", "HEAD~1", "HEAD"], text=True, stderr=subprocess.DEVNULL)[:8000]
        return commit, parent, diff
    except Exception:
        return "", "", ""


def cmd_init_cases(svc: AscendRAGService, args: argparse.Namespace) -> None:
    """Import 50-case manifest, compute 910B4 Empirical Roofline lower bounds, rank by optimization headroom."""
    manifest = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
    cases = manifest["cases"] if isinstance(manifest, dict) else manifest
    op = args.operator or (manifest.get("operator") if isinstance(manifest, dict) else "UnknownOp")
    soc = args.soc or svc.cfg.target_soc
    cache_mode = args.cache_mode

    per_shape = []
    priority_rows = []
    for i, c in enumerate(cases):
        cname = str(c.get("case_name") or c.get("name") or f"case_{i:02d}")
        actual = c.get("baseline_us")
        prof = analyze_msprof(
            svc.cfg,
            operator=op,
            case_name=cname,
            soc=soc,
            actual_us=actual,
            read_bytes=c.get("read_bytes"),
            write_bytes=c.get("write_bytes"),
            flops=c.get("flops"),
            compute_unit=c.get("compute_unit", "vector"),
            dtype=c.get("dtype", "fp16"),
            cache_mode=cache_mode,
            save_report=False,
        )
        rf = prof["roofline"]
        weight = float(c.get("weight", 1.0))
        headroom = max(0.0, float(rf["headroom_us"] or 0.0))
        per_shape.append({
            "case_name": cname,
            "shape": str(c.get("shape", "")),
            "dtype": str(c.get("dtype", "fp16")),
            "baseline_us": actual,
            "candidate_us": actual,
            "roofline_min_us": rf["roofline_min_us"],
            "roofline_efficiency_pct": rf["roofline_efficiency_pct"],
            "correctness": "pass",
            "bottleneck": prof["diagnosis"]["primary_bottleneck"],
        })
        priority_rows.append({
            "case_name": cname,
            "shape": c.get("shape", ""),
            "baseline_us": actual,
            "roofline_min_us": rf["roofline_min_us"],
            "eff_pct": rf["roofline_efficiency_pct"],
            "headroom_us": round(headroom, 3),
            "weighted_roi": round(headroom * weight, 3),
            "bottleneck": prof["diagnosis"]["primary_bottleneck"],
            "priority": rf["optimization_priority"],
        })

    rec = svc.record_experiment(
        experiment_id=args.baseline_id or f"BASE-{op}-{soc}",
        operator=op,
        hypothesis=f"Initial {len(cases)}-case 910B4 baseline & Empirical Roofline lower-bound calibration",
        modification="baseline",
        status="baseline",
        soc=soc,
        correctness="pass",
        per_shape_results=per_shape,
    )
    priority_rows.sort(key=lambda x: -x["weighted_roi"])
    print(f"# 50-Case Empirical Roofline Hit-List — {op} ({soc}, {cache_mode})")
    print(f"Baseline recorded: `{rec['experiment_id']}` ({len(per_shape)} cases)\n")
    print("| Rank | Case | Shape | Baseline (us) | Roofline T_min (us) | Eff % | Headroom (us) | Primary Bottleneck | Priority |")
    print("|---|---|---|---|---|---|---|---|---|")
    for idx, r in enumerate(priority_rows[:25], 1):
        print(f"| {idx} | `{r['case_name']}` | `{r['shape']}` | {r['baseline_us']} | {r['roofline_min_us']} | {r['eff_pct']}% | {r['headroom_us']} | `{r['bottleneck']}` | **{r['priority']}** |")


def cmd_run_round(svc: AscendRAGService, args: argparse.Namespace) -> None:
    """Execute one mandatory closed-loop optimization round and emit the next Decision Brief."""
    # 1. Pre-compile Static AST & UB 192KB Audit
    audit_report = None
    if args.kernel_file:
        audit_report = svc.audit_ascendc_kernel(args.kernel_file, soc=args.soc, dtype=args.dtype)
        print(f"[AUDIT] {args.kernel_file}: engine={audit_report['ast_engine']}, UB={audit_report['ub_budget']['utilization_pct']}%, critical/high={audit_report['critical_or_high']}")
        for f in audit_report["findings"]:
            if f["severity"] in {"CRITICAL", "ERROR", "HIGH"}:
                print(f"  - [{f['severity']}] L{f['line']} ({f['category']}): {f['message']} -> {f['fix']}")

    # 2. Capture git commit & diff automatically
    commit, parent, diff = _git_info(args.repo_dir)
    if args.git_commit:
        commit = args.git_commit

    # 3. Optional correctness & benchmark execution
    correctness = args.correctness
    failure_reason = args.failure_reason or ""
    if args.correctness_cmd:
        cr = svc.run_correctness(command=args.correctness_cmd, cwd=args.repo_dir)
        correctness = "pass" if cr.get("passed") else "fail"
        if not cr.get("passed"):
            failure_reason = f"Correctness failed (rc={cr.get('exit_code')}): {(cr.get('stderr_tail') or cr.get('stdout_tail') or '')[:300]}"

    per_shape = json.loads(Path(args.results_json).read_text(encoding="utf-8")) if args.results_json else []
    if args.benchmark_cmd and correctness != "fail":
        br = svc.run_benchmark(command=args.benchmark_cmd, cwd=args.repo_dir)
        if not br.get("passed"):
            failure_reason = f"Benchmark command failed (rc={br.get('exit_code')})"
        elif not per_shape and br.get("parsed_latencies_us"):
            per_shape = [{"case_name": f"case_{i:02d}", "candidate_us": lat, "correctness": correctness} for i, lat in enumerate(br["parsed_latencies_us"])]

    # 4. Parse optional msprof op 8-CSV directory
    prof_report = None
    if args.msprof_path:
        prof_report = svc.analyze_msprof(
            operator=args.operator,
            case_name=args.target_case or "",
            soc=args.soc,
            msprof_path=args.msprof_path,
            dtype=args.dtype,
            attach_rag_evidence=False,
        )

    # 5. Auto-determine experiment status (anti-regression!)
    status = args.status
    if not status:
        if correctness == "fail":
            status = "failed"
        elif args.baseline_us and args.candidate_us:
            status = "success" if args.candidate_us < args.baseline_us * 0.99 else "rolled_back"
            if status == "rolled_back" and not failure_reason:
                failure_reason = f"No gain or regression: {args.baseline_us}us -> {args.candidate_us}us"
        else:
            status = "recorded"

    rec = svc.record_experiment(
        operator=args.operator,
        hypothesis=args.hypothesis,
        modification=args.modification,
        status=status,
        git_commit=commit,
        parent_commit=parent,
        git_diff=diff,
        soc=args.soc,
        dtype=args.dtype,
        correctness=correctness,
        baseline_us=args.baseline_us,
        candidate_us=args.candidate_us,
        failure_reason=failure_reason,
        bottleneck=(prof_report["diagnosis"]["primary_bottleneck"] if prof_report and "diagnosis" in prof_report else args.bottleneck),
        profiling=(prof_report["pipeline_metrics"] if prof_report and "pipeline_metrics" in prof_report else None),
        per_shape_results=per_shape,
        notes=args.notes or "",
    )
    print(f"\n[RECORDED] {rec['experiment_id']} | status={rec['status']} | speedup={rec['speedup']}x | shapes={rec['shapes_recorded']}\n")

    # 6. Auto-emit Next-Round Zero-Noise Decision Brief for the worst lagging case!
    lb = svc.get_case_leaderboard(args.operator, soc=args.soc, limit=5)
    target_case = args.target_case
    target_actual = args.candidate_us
    target_shape = ""
    if not target_case and lb["champions"]:
        worst = lb["champions"][0]
        target_case = worst["case_name"]
        target_actual = worst["candidate_us"]
        target_shape = worst.get("shape", "")

    brief = svc.build_optimization_brief(
        operator=args.operator,
        case_name=target_case or "",
        shape=target_shape,
        dtype=args.dtype,
        soc=args.soc,
        actual_us=target_actual,
        read_bytes=args.read_bytes,
        write_bytes=args.write_bytes,
        msprof_path=args.msprof_path,
    )
    print(format_as_markdown(brief))


def main() -> None:
    p = argparse.ArgumentParser(description="Mandatory Closed-Loop 50-Case Operator Optimization Harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("init-cases", help="Import 50-case manifest & compute 910B4 Empirical Roofline Hit-List")
    s1.add_argument("cases_json", help="JSON list/object of 50 cases: [{case_name, shape, dtype, read_bytes, write_bytes, flops, baseline_us, weight}]")
    s1.add_argument("--operator")
    s1.add_argument("--soc")
    s1.add_argument("--cache-mode", choices=["cold_l2", "warm_l2"], default="cold_l2")
    s1.add_argument("--baseline-id")

    s2 = sub.add_parser("run-round", help="Audit -> Run -> Auto-Record Experiment -> Emit Next Decision Brief")
    s2.add_argument("--operator", required=True)
    s2.add_argument("--hypothesis", required=True)
    s2.add_argument("--modification", required=True)
    s2.add_argument("--repo-dir")
    s2.add_argument("--kernel-file")
    s2.add_argument("--git-commit", default="")
    s2.add_argument("--soc")
    s2.add_argument("--dtype", default="fp16")
    s2.add_argument("--correctness", default="unknown")
    s2.add_argument("--correctness-cmd")
    s2.add_argument("--benchmark-cmd")
    s2.add_argument("--results-json", help="Optional JSON array of per_shape_results")
    s2.add_argument("--msprof-path", help="Optional msprof op output directory (8 CSVs) or single CSV")
    s2.add_argument("--baseline-us", type=float)
    s2.add_argument("--candidate-us", type=float)
    s2.add_argument("--read-bytes", type=int)
    s2.add_argument("--write-bytes", type=int)
    s2.add_argument("--target-case", default="")
    s2.add_argument("--status", default="")
    s2.add_argument("--bottleneck", default="")
    s2.add_argument("--failure-reason", default="")
    s2.add_argument("--notes", default="")

    args = p.parse_args()
    svc = AscendRAGService(load_config())
    if args.cmd == "init-cases":
        cmd_init_cases(svc, args)
    else:
        cmd_run_round(svc, args)


if __name__ == "__main__":
    main()
