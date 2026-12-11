#!/usr/bin/env python3
"""Claude Code Stop Hook (Anti-Premature-Stop Guard):
Only activates when `.opt_sprint_state.json` exists in cwd (zero interference with normal sessions).
Prevents Flash models from quitting mid-sprint with dirty uncommitted edits or unverified champions.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        return

    # Avoid infinite Stop loops: if Claude already received one stop-block feedback in this turn, allow stop
    if payload.get("stop_hook_active"):
        return

    cwd = Path(str(payload.get("cwd") or os.getcwd()))
    state_file = cwd / ".opt_sprint_state.json"
    if not state_file.is_file():
        return

    reasons: list[str] = []
    # Check for uncommitted edits in whitelisted operator files
    try:
        st = subprocess.check_output(["git", "-C", str(cwd), "status", "--porcelain"], text=True, timeout=5)
        dirty = [
            l[3:].strip()
            for l in st.splitlines()
            if len(l) >= 4 and not l[3:].strip().endswith(".opt_sprint_state.json")
        ]
        if dirty:
            reasons.append(
                f"Uncommitted operator edits remain ({', '.join(dirty[:5])}). "
                "Either verify via bench-gatekeeper & commit champion, OR revert via `git checkout -- .` and record rolled_back via `record_experiment`."
            )
    except Exception:
        pass

    # Check if actionable high-headroom niches remain without convergence
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        hr = state.get("headroom") or {}
        rec_pts = float(hr.get("total_recoverable_pts") or 0.0)
        stalls = state.get("stalls_by_niche") or {}
        top_targets = hr.get("top_targets") or []
        if top_targets and rec_pts > 1.5:
            top_niche = top_targets[0].get("niche", "unknown")
            if int(stalls.get(top_niche, 0)) < 3:
                reasons.append(
                    f"Sprint NOT converged: {rec_pts:.2f} recoverable points remain (top niche: `{top_niche}`, "
                    f"case {top_targets[0].get('case_id')} at {top_targets[0].get('time_us')}us vs tbest {top_targets[0].get('tbest_us')}us). "
                    "Continue iterating or trigger Breakthrough Mode before stopping."
                )
    except Exception:
        pass

    if reasons:
        print(
            json.dumps(
                {
                    "decision": "block",
                    "reason": "ANTI-PREMATURE-STOP GUARD:\n- " + "\n- ".join(reasons),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
