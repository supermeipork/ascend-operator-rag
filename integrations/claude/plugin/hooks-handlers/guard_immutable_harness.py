#!/usr/bin/env python3
"""Claude Code PreToolUse Hook (matcher: Edit|Write):
Hard-locks read-only evaluation harness files (fiftyevaluation/harness/*, data/*, runner/*, env.sh)
and enforces the 7-file editable whitelist inside ConfusionTransposeD / operator competition repos.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

IMMUTABLE_SEGMENTS = (
    "/harness/",
    "/runner/",
    "/data/cases50",
    "/data/platform_meta",
    "/data/tbest_roofline",
    "/samples/reference.py",
    "/samples/case.json",
    "/env.sh",
    "/CMakeLists.txt",
    "/build.sh",
)

WHITELIST_7_SUFFIXES = (
    "op_host/confusion_transpose_d_def.cpp",
    "op_host/confusion_transpose_d_infershape.cpp",
    "op_host/confusion_transpose_d_tiling.cpp",
    "op_kernel/confusion_transpose_d.cpp",
    "op_kernel/confusion_transpose_d.h",
    "op_kernel/confusion_transpose_d_tiling_data.h",
    "op_kernel/confusion_transpose_d_tiling_key.h",
)


def _deny(reason: str) -> None:
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        return

    tool_input = payload.get("tool_input") or {}
    fpath = str(tool_input.get("file_path") or tool_input.get("path") or "")
    if not fpath:
        return

    norm = fpath.replace("\\", "/")
    cwd = str(payload.get("cwd") or os.getcwd()).replace("\\", "/")

    # 1. Always protect fiftyevaluation immutable harness/data/runner files
    in_eval = ("fiftyevaluation" in norm) or ("fiftyevaluation" in cwd)
    in_ctd = ("confusiontransposed" in norm.lower()) or ("confusiontransposed" in cwd.lower())
    if in_eval or in_ctd:
        for seg in IMMUTABLE_SEGMENTS:
            if norm.endswith(seg) or seg in norm:
                _deny(
                    f"IMMUTABLE HARNESS GUARD: Editing '{fpath}' is strictly forbidden. "
                    "Evaluation harness, data, runner, build.sh, and CMakeLists.txt are read-only."
                )
                return

    # 2. Enforce 7-file whitelist inside ConfusionTransposeD code tree (or when ASCEND_STRICT_7FILES=1)
    strict = os.environ.get("ASCEND_STRICT_7FILES", "0") == "1"
    if (in_ctd or (in_eval and "/code/" in norm) or strict) and (
        "/op_host/" in norm or "/op_kernel/" in norm or "/examples/" in norm or "/tests/" in norm
    ):
        if not any(norm.endswith(sfx) for sfx in WHITELIST_7_SUFFIXES):
            _deny(
                f"7-FILE WHITELIST GUARD: '{fpath}' is outside the 7 editable operator source files:\n"
                + "\n".join(f"  - {x}" for x in WHITELIST_7_SUFFIXES)
            )
            return


if __name__ == "__main__":
    main()
