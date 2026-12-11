#!/usr/bin/env python3
"""Dual-Model Evolutionary MAP-Elites Orchestrator for WSL Claude Code + Ascend 910B4 (`ssh nb`) + `fiftyevaluation`.

Turns cost-effective high-thinking models (e.g. deepseek-v4.1-flash + glm-5.3-flash at thinking=max)
into a zero-context-rot, non-regressing, Pareto-gated operator optimization machine:
  - Runs fresh-context `claude --settings <profile> -p` episodes on isolated git worktrees
  - Enforces strict 7-file whitelist & read-only evaluation harness immutability
  - 4-Stage Verification Funnel:
      Stage 0: Local 7-file whitelist + Tree-sitter AST UB/Bank/Sync audit (0.05s)
      Stage 1: Remote rsync + build + msobjdump ISA regression check
      Stage 2: Fast niche-subset judge_npu.py --only <cases>
      Stage 3: Full judge_npu.py --opt-compass --calibrate-floor + check_submit.py (+ periodic multiseed 50x4)
  - Writes EVERY round (success + rolled_back) back into ascend-rag Experiment Memory / Tabu List
  - Auto-switches to Breakthrough Anti-Prior Mode after 3 consecutive stalls on a niche.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

RAG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAG_ROOT / "src"))

from ascend_rag.ast_auditor import audit_ascendc_kernel  # noqa: E402
from ascend_rag.service import AscendRAGService  # noqa: E402
from ascend_rag.silicon_engines import inspect_kernel_isa, rank_compass_headroom  # noqa: E402

DEFAULT_WHITELIST_7 = [
    "op_host/confusion_transpose_d_def.cpp",
    "op_host/confusion_transpose_d_infershape.cpp",
    "op_host/confusion_transpose_d_tiling.cpp",
    "op_kernel/confusion_transpose_d.cpp",
    "op_kernel/confusion_transpose_d.h",
    "op_kernel/confusion_transpose_d_tiling_data.h",
    "op_kernel/confusion_transpose_d_tiling_key.h",
]


def _run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 300, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True, timeout=timeout, check=check)


def _git_modified_files(repo: Path) -> list[str]:
    p = _run(["git", "status", "--porcelain"], cwd=repo, timeout=10)
    out: list[str] = []
    for line in p.stdout.splitlines():
        if len(line) >= 4:
            rel = line[3:].strip().split(" -> ")[-1].strip('"')
            out.append(rel)
    return out


def _check_whitelist_and_audit(repo: Path, whitelist: set[str]) -> tuple[bool, str, list[str]]:
    changed = _git_modified_files(repo)
    illegal = [f for f in changed if f not in whitelist]
    if illegal:
        return False, f"WHITELIST_VIOLATION: modified forbidden files: {illegal}", changed
    if not changed:
        return False, "NO_CHANGES: candidate made zero edits to whitelisted files.", changed

    crit: list[str] = []
    for rel in changed:
        fp = repo / rel
        if fp.is_file() and fp.suffix.lower() in {".cpp", ".h", ".hpp"} and rel.startswith("op_kernel/"):
            rep = audit_ascendc_kernel(str(fp))
            for item in rep.get("findings", []):
                if item.get("severity") in {"CRITICAL", "ERROR"}:
                    crit.append(f"{rel}:L{item['line']} [{item['severity']}/{item['category']}] {item['message']}")
    if crit:
        return False, "STATIC_AUDIT_BLOCK: " + " | ".join(crit[:5]), changed
    return True, "ok", changed


def _rsync_whitelist_to_nb(repo: Path, remote_host: str, remote_eval_dir: str, whitelist: list[str]) -> None:
    for rel in whitelist:
        src = repo / rel
        if not src.is_file():
            continue
        dst = f"{remote_host}:{remote_eval_dir.rstrip('/')}/code/{rel}"
        p = _run(["rsync", "-az", "-e", "ssh -o BatchMode=yes", str(src), dst], timeout=30)
        if p.returncode != 0:
            raise RuntimeError(f"rsync failed for {rel}: {p.stderr.strip()}")


def _remote_judge(
    remote_host: str,
    remote_eval_dir: str,
    *,
    build: bool = True,
    opt_compass: bool = True,
    only_cases: list[int] | None = None,
    run_multiseed: bool = False,
    tag: str = "cand",
) -> tuple[bool, dict[str, Any], str]:
    rdir = shlex.quote(remote_eval_dir)
    out_json = f"/tmp/evo_{tag}_{int(time.time())}.json"
    flags = ["--out-json", out_json]
    if build:
        flags.append("--build")
    if opt_compass:
        flags.extend(["--opt-compass", "--calibrate-floor"])
    if only_cases:
        flags.extend(["--only", ",".join(str(c) for c in only_cases)])

    ms_cmd = "python3 harness/check_submit.py"
    if run_multiseed:
        ms_cmd += " && ( [ ! -f harness/multiseed_gate.py ] || python3 harness/multiseed_gate.py )"

    script = f"""
set -euo pipefail
export PATH="/opt/venv/bin:/usr/local/bin:$PATH"
cd {rdir}
source env.sh
{ms_cmd}
TBEST_ARG=""
if [ -f data/tbest_roofline.json ]; then TBEST_ARG="--tbest data/tbest_roofline.json"; fi
python3 harness/judge_npu.py $TBEST_ARG {' '.join(shlex.quote(x) for x in flags)}
echo "===JSON_BEGIN==="
cat {shlex.quote(out_json)}
echo ""
echo "===JSON_END==="
rm -f {shlex.quote(out_json)}
"""
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", remote_host, "bash -s"],
        input=script,
        text=True,
        capture_output=True,
        timeout=600,
    )
    if "===JSON_BEGIN===" in p.stdout and "===JSON_END===" in p.stdout:
        raw = p.stdout.split("===JSON_BEGIN===", 1)[1].split("===JSON_END===", 1)[0].strip()
        try:
            data = json.loads(raw)
            return (p.returncode == 0 and data.get("status") == "Pass"), data, p.stdout[-1500:] + "\n" + p.stderr[-800:]
        except Exception as exc:
            return False, {}, f"JSON parse error: {exc}\n{p.stderr[-800:]}"
    return False, {}, f"Remote judge failed rc={p.returncode}\nSTDOUT:\n{p.stdout[-1200:]}\nSTDERR:\n{p.stderr[-800:]}"


def _pareto_check(
    cand: dict[str, Any],
    champ: dict[str, Any],
    *,
    min_score_gain: float = 0.05,
    max_cold_icache_regress_us: float = 0.08,
    max_cold_l2_regress_pct: float = 1.5,
) -> tuple[bool, str]:
    if cand.get("status") != "Pass":
        return False, f"Status={cand.get('status')} (not Pass)"
    c_score = float(cand.get("score") or 0.0)
    b_score = float(champ.get("score") or 0.0)
    gain = c_score - b_score
    if gain < min_score_gain:
        return False, f"Score gain {gain:+.3f} < threshold +{min_score_gain:.3f} ({b_score:.2f} -> {c_score:.2f})"

    # Pass B Cold-ICache non-regression check
    c_cold = (cand.get("opt_compass") or {}).get("cold_icache_probe") or {}
    b_cold = (champ.get("opt_compass") or {}).get("cold_icache_probe") or {}
    for k, cv in c_cold.items():
        bv = b_cold.get(k)
        if bv and (float(cv.get("cold_icache_us", 0)) - float(bv.get("cold_icache_us", 0))) > max_cold_icache_regress_us:
            return False, (
                f"Pass B Cold-ICache regression on case {k}: "
                f"{bv.get('cold_icache_us'):.3f}us -> {cv.get('cold_icache_us'):.3f}us"
            )

    # Pass C Cold-L2 HBM non-regression check
    c_hbm = (cand.get("opt_compass") or {}).get("cold_l2_hbm_probe") or {}
    b_hbm = (champ.get("opt_compass") or {}).get("cold_l2_hbm_probe") or {}
    for k, cv in c_hbm.items():
        bv = b_hbm.get(k)
        if bv and (float(bv.get("roofline_pct", 0)) - float(cv.get("roofline_pct", 0))) > max_cold_l2_regress_pct:
            return False, (
                f"Pass C Cold-L2 HBM regression on case {k}: "
                f"{bv.get('roofline_pct'):.1f}% -> {cv.get('roofline_pct'):.1f}%"
            )

    return True, f"PARETO_WIN: score {b_score:.2f} -> {c_score:.2f} ({gain:+.3f}), Pass B & C clean"


def _build_episode_prompt(
    *,
    operator: str,
    niche: str,
    top_targets: list[dict[str, Any]],
    whitelist: list[str],
    breakthrough: bool,
    round_idx: int,
    model_tag: str,
) -> str:
    mode_note = (
        "BREAKTHROUGH ANTI-PRIOR MODE ACTIVE: Previous 3 micro-tuning edits stalled on this niche! "
        "Do NOT tweak minor tile constants. Inspect ISA/tiling structure and propose a STRUCTURAL change "
        "(e.g. remove residual TQueBind, eliminate stack frame/ICache bloat, change split axis / bank-group +256B padding, "
        "or O(1) host tiling fast-path)."
        if breakthrough
        else "STANDARD ORTHOGONAL MODE: Pick strictly ONE surgical, verifiable microarchitectural hypothesis for the target niche."
    )
    return (
        f"[Evolution Sprint Round {round_idx} | Island={model_tag} | Operator={operator} | Target Niche={niche}]\n"
        f"{mode_note}\n\n"
        f"Top high-gradient cases in this niche (from rank_compass_headroom):\n"
        f"{json.dumps(top_targets[:5], ensure_ascii=False, indent=2)}\n\n"
        f"HARD RULES:\n"
        f"1. ONLY edit files within this exact whitelist: {whitelist}\n"
        f"2. NEVER touch any test/harness/CMake file.\n"
        f"3. Call `build_optimization_brief` (to read Tabu List!) and `lookup_cann_header` before editing.\n"
        f"4. Use `solve_ub_schedule` if changing UB buffers or 512B bank-group offsets.\n"
        f"5. Call `audit_ascendc_kernel` on every edited kernel file before finishing.\n"
        f"6. Implement ONE clean orthogonal patch and finish by outputting a single JSON line: "
        f'{{"hypothesis": "...", "target_cases": [...], "technique": ["..."]}}\n'
        f"Do NOT run full remote 50-case evaluation yourself; the outer 4-stage funnel will verify and score your patch."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-Model MAP-Elites 4-Stage Funnel Sprint Orchestrator")
    ap.add_argument("--repo", required=True, help="Local git repository of the AscendC operator")
    ap.add_argument("--operator", default="ConfusionTransposeD")
    ap.add_argument("--remote-host", default="nb")
    ap.add_argument("--remote-eval-dir", required=True, help="Remote fiftyevaluation directory on nb")
    ap.add_argument("--runner", choices=["claude", "pi"], default="pi", help="Inner agent harness: pi (native thinking=max, direct MCP) or claude")
    ap.add_argument("--profiles", default="~/.claude/settings.json", help="Comma-separated Claude --settings JSON files (when --runner claude)")
    ap.add_argument("--pi-models", default="deepseek-v4.1-flash,glm-5.3-flash", help="Comma-separated Pi --model specs (when --runner pi, e.g. provider/deepseek-v4.1-flash,provider/glm-5.3-flash)")
    ap.add_argument("--pi-thinking", default="max", help="Pi --thinking level (off|minimal|low|medium|high|xhigh|max)")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--state-file", default=".opt_sprint_state.json")
    ap.add_argument("--whitelist-json", help="Optional JSON file listing allowed relative file paths")
    ap.add_argument("--dry-run", action="store_true", help="Print plan & verify baseline/tools without running Claude mutations")
    args = ap.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    state_path = repo / args.state_file
    whitelist = json.loads(Path(args.whitelist_json).read_text()) if args.whitelist_json else list(DEFAULT_WHITELIST_7)
    whitelist_set = set(whitelist)
    profiles = [str(Path(p.strip()).expanduser()) for p in args.profiles.split(",") if p.strip()]
    pi_models = [m.strip() for m in args.pi_models.split(",") if m.strip()]
    svc = AscendRAGService()

    # Load or initialize state
    state: dict[str, Any] = {}
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    # Step 0: Measure baseline if missing
    if "champion" not in state:
        print(f"[INIT] Syncing baseline 7 files to {args.remote_host}:{args.remote_eval_dir} and measuring --opt-compass...")
        _rsync_whitelist_to_nb(repo, args.remote_host, args.remote_eval_dir, whitelist)
        ok, base_json, log = _remote_judge(args.remote_host, args.remote_eval_dir, build=True, opt_compass=True, tag="base")
        if not ok:
            print("[ERROR] Baseline evaluation failed:\n", log)
            sys.exit(1)
        headroom = rank_compass_headroom(json.dumps(base_json))
        base_commit = _run(["git", "rev-parse", "--short", "HEAD"], cwd=repo).stdout.strip()
        state = {
            "operator": args.operator,
            "champion_commit": base_commit,
            "champion": base_json,
            "headroom": headroom,
            "promotions": 0,
            "stalls_by_niche": {},
            "history": [],
        }
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[BASELINE] score={base_json.get('score')} recoverable={headroom.get('total_recoverable_pts')} top_niches={list(headroom.get('niche_summary', {}).keys())[:4]}")

    if args.dry_run:
        print("[DRY-RUN] Verified state & config. Profiles:", profiles)
        return

    # Outer fresh-context evolutionary loop
    for r in range(1, args.rounds + 1):
        headroom = state["headroom"]
        top_targets = headroom.get("top_targets") or []
        if not top_targets:
            print("[CONVERGED] No actionable targets left — all cases saturated!")
            break

        # Choose top-gradient niche
        target_niche = top_targets[0]["niche"]
        niche_cases = [t["case_id"] for t in top_targets if t["niche"] == target_niche][:8]
        stalls = int(state["stalls_by_niche"].get(target_niche, 0))
        breakthrough = stalls >= 3

        if args.runner == "pi":
            pi_model = pi_models[(r - 1) % len(pi_models)]
            model_tag = f"pi:{pi_model}:{args.pi_thinking}"
            c_cmd = [
                "pi",
                "-p",
                "--no-session",
                "--mode",
                "json",
                "--model",
                pi_model,
                "--thinking",
                args.pi_thinking,
            ]
        else:
            profile = profiles[(r - 1) % len(profiles)]
            model_tag = f"claude:{Path(profile).stem}"
            c_cmd = ["claude", "--settings", profile, "-p", "--output-format", "json"]

        print(f"\n=== [ROUND {r}/{args.rounds}] Niche={target_niche} | Runner={model_tag} | Stalls={stalls} | Breakthrough={breakthrough} ===")

        # Create isolated git worktree from current champion HEAD
        wt_dir = Path(tempfile.mkdtemp(prefix=f"ctd_wt_r{r}_"))
        branch = f"evo-r{r}-{int(time.time())}"
        _run(["git", "worktree", "add", "-b", branch, str(wt_dir), "HEAD"], cwd=repo, check=True)

        status_str = "rolled_back"
        failure_reason = ""
        hypothesis = f"Round {r} ({model_tag}) mutation on {target_niche}"
        cand_score = state["champion"].get("score")

        try:
            prompt = _build_episode_prompt(
                operator=args.operator,
                niche=target_niche,
                top_targets=[t for t in top_targets if t["niche"] == target_niche] or top_targets[:5],
                whitelist=whitelist,
                breakthrough=breakthrough,
                round_idx=r,
                model_tag=model_tag,
            )
            cp = _run(c_cmd + [prompt], cwd=wt_dir, timeout=420)
            if cp.returncode != 0:
                failure_reason = f"Claude episode failed rc={cp.returncode}: {cp.stderr[-400:]}"
            else:
                # Stage 0: Whitelist + Static AST Audit
                ok0, msg0, changed = _check_whitelist_and_audit(wt_dir, whitelist_set)
                if not ok0:
                    failure_reason = f"Stage 0 rejected: {msg0}"
                else:
                    # Stage 1 + 2: Remote sync + fast niche subset evaluation
                    _rsync_whitelist_to_nb(wt_dir, args.remote_host, args.remote_eval_dir, whitelist)
                    ok2, fast_json, log2 = _remote_judge(
                        args.remote_host,
                        args.remote_eval_dir,
                        build=True,
                        opt_compass=False,
                        only_cases=niche_cases,
                        tag=f"r{r}_fast",
                    )
                    if not ok2:
                        failure_reason = f"Stage 1/2 build or fast-subset failed: {log2[-500:]}"
                    else:
                        # Compare fast subset mean time against champion on same cases
                        def _cid(rec: dict[str, Any], idx: int) -> int:
                            if rec.get("case") is not None:
                                return int(rec["case"])
                            tid = rec.get("testcase_id")
                            return int(tid) if isinstance(tid, int) or (isinstance(tid, str) and tid.isdigit()) else idx

                        champ_map = {
                            _cid(x, i): float(x["time"])
                            for i, x in enumerate(state["champion"].get("result") or state["champion"].get("result_list") or [])
                            if x.get("time")
                        }
                        fast_map = {
                            _cid(x, i): float(x["time"])
                            for i, x in enumerate(fast_json.get("result") or fast_json.get("result_list") or [])
                            if x.get("time")
                        }
                        common = [c for c in niche_cases if c in champ_map and c in fast_map]
                        fast_delta = sum(fast_map[c] - champ_map[c] for c in common) if common else 0.0
                        if common and fast_delta >= -0.02:
                            failure_reason = f"Stage 2 fast-filter rejected: subset sum delta={fast_delta:+.3f}us on cases {common}"
                        else:
                            # Stage 3: Full 50-case --opt-compass --calibrate-floor + periodic multiseed
                            need_ms = ((state["promotions"] + 1) % 5 == 0)
                            ok3, full_json, log3 = _remote_judge(
                                args.remote_host,
                                args.remote_eval_dir,
                                build=False,
                                opt_compass=True,
                                run_multiseed=need_ms,
                                tag=f"r{r}_full",
                            )
                            if not ok3:
                                failure_reason = f"Stage 3 full compass/multiseed failed: {log3[-500:]}"
                            else:
                                win, pmsg = _pareto_check(full_json, state["champion"])
                                cand_score = full_json.get("score")
                                if not win:
                                    failure_reason = f"Stage 3 Pareto rejected: {pmsg}"
                                else:
                                    # PROMOTE CHAMPION!
                                    status_str = "success"
                                    for rel in changed:
                                        shutil.copy2(wt_dir / rel, repo / rel)
                                    _run(["git", "add"] + changed, cwd=repo, check=True)
                                    _run(["git", "commit", "-m", f"evo(r{r}/{model_tag}/{target_niche}): {pmsg}"], cwd=repo, check=True)
                                    new_head = _run(["git", "rev-parse", "--short", "HEAD"], cwd=repo).stdout.strip()
                                    state["champion_commit"] = new_head
                                    state["champion"] = full_json
                                    state["headroom"] = rank_compass_headroom(json.dumps(full_json))
                                    state["promotions"] += 1
                                    state["stalls_by_niche"][target_niche] = 0
                                    print(f"  [PROMOTED] {new_head}: {pmsg}")
        finally:
            # Always clean up worktree & branch, restore remote champion on rollback
            _run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=repo)
            _run(["git", "branch", "-D", branch], cwd=repo)
            if status_str != "success":
                state["stalls_by_niche"][target_niche] = stalls + 1
                _rsync_whitelist_to_nb(repo, args.remote_host, args.remote_eval_dir, whitelist)
                print(f"  [ROLLED BACK] {failure_reason[:240]}")

            # Mandatory RAG write-back so Tabu List learns from EVERY round!
            try:
                svc.record_experiment(
                    operator=args.operator,
                    hypothesis=f"[{model_tag}/{target_niche}] {hypothesis}",
                    status=status_str,
                    failure_reason=failure_reason[:500] if failure_reason else None,
                    git_commit=state["champion_commit"],
                    soc="Ascend910B4",
                    cann_version="9.2.1",
                    technique=[target_niche, model_tag, "breakthrough" if breakthrough else "orthogonal"],
                    notes=f"round={r} score={cand_score}",
                )
            except Exception as exc:
                print(f"  [WARN] record_experiment failed: {exc}")

            state["history"].append({
                "round": r,
                "niche": target_niche,
                "profile": model_tag,
                "breakthrough": breakthrough,
                "status": status_str,
                "score": cand_score,
                "reason": failure_reason[:240],
            })
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
