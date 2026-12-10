#!/usr/bin/env python3
"""Antigravity PreToolUse Hook (matcher: run_command):
Automatically audits modified AscendC .cpp/.h files via Tree-sitter AST + 192KB UB/Bank/Sync/Dtype rules
BEFORE compilation commands execute, preventing wasted 30s+ compile-fail cycles on 910B4.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

BUILD_CMD_RE = re.compile(r"\b(bisheng|ccec|cmake|build\.sh|msopgen|bash\s+build|make\b|ninja\b)\b", re.IGNORECASE)


def _find_rag_src() -> Path | None:
    for i, a in enumerate(sys.argv[1:]):
        if a == "--root" and i + 2 < len(sys.argv):
            p = Path(sys.argv[i + 2]) / "src"
            if (p / "ascend_rag").is_dir():
                return p
    env = os.environ.get("ASCEND_RAG_ROOT")
    if env and (Path(env) / "src" / "ascend_rag").is_dir():
        return Path(env) / "src"
    cand = Path(__file__).resolve().parents[4] / "src"
    if (cand / "ascend_rag").is_dir():
        return cand
    home_cand = Path.home() / "ascend-operator-rag" / "src"
    if (home_cand / "ascend_rag").is_dir():
        return home_cand
    return None


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        print(json.dumps({"decision": "allow"}))
        return

    tool_args = (payload.get("toolCall") or {}).get("args") or {}
    cmd = str(tool_args.get("CommandLine") or "")
    cwd = str(payload.get("cwd") or "")

    # Fast path: ignore non-compile commands immediately
    if not cmd or not BUILD_CMD_RE.search(cmd) or not cwd or not Path(cwd).is_dir():
        print(json.dumps({"decision": "allow"}))
        return

    src_dir = _find_rag_src()
    if src_dir is None:
        print(json.dumps({"decision": "allow"}))
        return

    # Find git-modified .cpp/.h/.hpp kernel files in cwd
    try:
        out = subprocess.check_output(
            ["git", "-C", cwd, "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except Exception:
        print(json.dumps({"decision": "allow"}))
        return

    cpp_files: list[Path] = []
    for line in out.splitlines():
        if len(line) < 4:
            continue
        rel = line[3:].strip().split(" -> ")[-1]
        p = Path(cwd) / rel
        if p.is_file() and p.suffix.lower() in {".cpp", ".h", ".hpp"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")[:3000]
            if any(k in txt for k in ("__aicore__", "kernel_operator.h", "AscendC", "TPipe", "TQue")):
                cpp_files.append(p)

    if not cpp_files:
        print(json.dumps({"decision": "allow"}))
        return

    sys.path.insert(0, str(src_dir))
    try:
        from ascend_rag.ast_auditor import audit_ascendc_kernel
    except Exception:
        print(json.dumps({"decision": "allow"}))
        return

    critical_notes: list[str] = []
    for fpath in cpp_files[:6]:
        rep = audit_ascendc_kernel(str(fpath))
        for item in rep.get("findings", []):
            if item.get("severity") in {"CRITICAL", "ERROR"}:
                critical_notes.append(f"{fpath.name}:L{item['line']} [{item['severity']}/{item['category']}] {item['message']}")

    if critical_notes:
        reason = (
            "Pre-compile AscendC Static Audit detected CRITICAL/ERROR silicon issues:\n- "
            + "\n- ".join(critical_notes[:5])
            + "\nFix these UB/alignment/dtype bugs before compiling, or approve to proceed anyway."
        )
        print(json.dumps({"decision": "ask", "reason": reason}, ensure_ascii=False))
        return

    print(json.dumps({"decision": "allow"}))


if __name__ == "__main__":
    main()
