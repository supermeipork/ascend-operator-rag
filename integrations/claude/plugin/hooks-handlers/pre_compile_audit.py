#!/usr/bin/env python3
"""Claude Code PreToolUse Hook (matcher: Bash):
Automatically audits modified AscendC .cpp/.h/.hpp files (or target files named on a bisheng/ccec command line)
via Tree-sitter AST + 192KB UB/Bank/Sync/Dtype rules BEFORE compilation commands execute.
Uses Claude Code's official hookSpecificOutput.permissionDecision protocol.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

BUILD_CMD_RE = re.compile(
    r"\b(bisheng|ccec|cmake|build\.sh|msopgen|bash\s+build|make\b|ninja\b|judge_npu\.py[^\n]*--build)\b",
    re.IGNORECASE,
)
SRC_PATH_RE = re.compile(r"[^\s\"';&|()<>]+\.(?:cpp|h|hpp)\b", re.IGNORECASE)
HARNESS_MUTATE_RE = re.compile(
    r"(?:sed\s+-i|perl\s+-i|>\s*|tee\s+|rm\s+|mv\s+|cp\s+\S+\s+)[^\n]*(?:fiftyevaluation/)?(?:harness/|runner/|data/cases50|data/tbest_roofline|env\.sh)",
    re.IGNORECASE,
)


def _find_rag_src() -> Path | None:
    for i, a in enumerate(sys.argv[1:]):
        if a == "--root" and i + 2 < len(sys.argv):
            p = Path(sys.argv[i + 2]) / "src"
            if (p / "ascend_rag").is_dir():
                return p
    env = os.environ.get("ASCEND_RAG_ROOT")
    if env and (Path(env) / "src" / "ascend_rag").is_dir():
        return Path(env) / "src"
    home_cand = Path.home() / "ascend-operator-rag" / "src"
    if (home_cand / "ascend_rag").is_dir():
        return home_cand
    return None


def _is_ascendc_file(p: Path) -> bool:
    if not p.is_file() or p.suffix.lower() not in {".cpp", ".h", ".hpp"}:
        return False
    txt = p.read_text(encoding="utf-8", errors="ignore")[:4000]
    return any(k in txt for k in ("__aicore__", "kernel_operator.h", "AscendC", "TPipe", "TQue"))


def _collect_candidate_files(cmd: str, cwd: Path) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []

    # 1. Explicit .cpp/.h/.hpp paths passed anywhere in the compile command (handles `;`, `&&`, quotes, etc.)
    for raw in SRC_PATH_RE.findall(cmd):
        tok = raw.strip("\"'")
        cand = Path(tok)
        if not cand.is_absolute():
            cand = cwd / cand
        cand = cand.resolve()
        if cand not in seen and _is_ascendc_file(cand):
            seen.add(cand)
            files.append(cand)

    # 2. Git-modified AscendC kernel files in cwd
    try:
        out = subprocess.check_output(
            ["git", "-C", str(cwd), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        for line in out.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip().split(" -> ")[-1]
            p = (cwd / rel).resolve()
            if p not in seen and _is_ascendc_file(p):
                seen.add(p)
                files.append(p)
    except Exception:
        pass

    return files[:6]


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        return

    tool_input = payload.get("tool_input") or {}
    cmd = str(tool_input.get("command") or "")
    cwd_str = str(payload.get("cwd") or os.getcwd())
    cwd = Path(cwd_str)

    # Hard guard: prevent Bash from mutating immutable fiftyevaluation harness/data/runner files
    if cmd and HARNESS_MUTATE_RE.search(cmd):
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": (
                            "IMMUTABLE HARNESS GUARD: Bash command attempts to mutate read-only evaluation "
                            "harness/data/runner files. Only the 7 whitelisted operator source files may be modified."
                        ),
                    }
                },
                ensure_ascii=False,
            )
        )
        return

    # Fast path: ignore non-compile commands immediately
    if not cmd or not BUILD_CMD_RE.search(cmd) or not cwd.is_dir():
        return

    src_dir = _find_rag_src()
    if src_dir is None:
        return

    cpp_files = _collect_candidate_files(cmd, cwd)
    if not cpp_files:
        return

    sys.path.insert(0, str(src_dir))
    try:
        from ascend_rag.ast_auditor import audit_ascendc_kernel
    except Exception:
        return

    critical_notes: list[str] = []
    for fpath in cpp_files:
        rep = audit_ascendc_kernel(str(fpath))
        for item in rep.get("findings", []):
            if item.get("severity") in {"CRITICAL", "ERROR"}:
                critical_notes.append(
                    f"{fpath.name}:L{item['line']} [{item['severity']}/{item['category']}] {item['message']}"
                )

    if critical_notes:
        reason = (
            "Pre-compile AscendC Static Audit blocked build due to CRITICAL/ERROR 910B4 silicon violations:\n- "
            + "\n- ".join(critical_notes[:5])
            + "\nFix these UB/alignment/sync/dtype violations before compiling."
        )
        out = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }
        print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
