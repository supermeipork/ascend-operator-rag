"""Safe configurable runner hooks for `run_correctness` and `run_benchmark`."""
from __future__ import annotations

import re
import subprocess
import time
from typing import Any

from .config import RAGConfig


def run_shell_hook(
    cfg: RAGConfig,
    *,
    kind: str,  # correctness | benchmark
    command: str | None = None,
    cwd: str | None = None,
    timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Execute a configured or explicit test/benchmark command and parse pass/fail + latency numbers."""
    rcfg = cfg.runner_cfg
    if not rcfg.get("allow_exec", True):
        return {"error": "Command execution disabled in config.yaml (runner.allow_exec=false)"}

    cmd = command or rcfg.get(f"{kind}_cmd", "")
    if not cmd:
        return {
            "status": "not_configured",
            "message": f"No {kind} command configured. Pass `command` explicitly or set `runner.{kind}_cmd` in config.yaml.",
        }

    timeout = int(timeout_sec or rcfg.get("default_timeout_sec", 180))
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd or None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = round(time.time() - t0, 3)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")

        # Extract latency numbers like "12.34 us" or "12.34μs"
        latencies = [float(m) for m in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(?:us|μs|usec)\b", combined, re.IGNORECASE)]
        passed_counts = re.findall(r"(\d+)\s*/\s*(\d+)\s*(?:pass|passed)", combined, re.IGNORECASE)

        return {
            "kind": kind,
            "command": cmd,
            "exit_code": proc.returncode,
            "passed": proc.returncode == 0,
            "elapsed_sec": elapsed,
            "parsed_latencies_us": latencies[:60],
            "parsed_pass_ratios": passed_counts[:10],
            "stdout_tail": (proc.stdout or "")[-4000:],
            "stderr_tail": (proc.stderr or "")[-2000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "kind": kind,
            "command": cmd,
            "passed": False,
            "error": f"Command timed out after {timeout}s",
            "stdout_tail": (exc.stdout.decode("utf-8", "ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))[-2000:],
        }
    except Exception as exc:
        return {"kind": kind, "command": cmd, "passed": False, "error": str(exc)}
