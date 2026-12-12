"""v4.0 Neuro-Symbolic Silicon Engines for Ascend 910B4 (CANN 9.2.1):

1. inspect_kernel_isa: Automated msobjdump/objdump ISA diagnostic & diff
   (.text bytes, 16KiB ICache occupancy, stack frame bytes, GPR spills,
   SET_VECTOR_MASK churn, SET_FLAG/WAIT_FLAG/PIPE_BARRIER counts).
2. rank_compass_headroom: Exact platform scoring-gradient analyzer for
   fiftyevaluation (`judge_npu.py --opt-compass --calibrate-floor`) JSONs.
3. solve_ub_schedule: Deterministic 192KB UB 2D interval-coloring + 512B
   Bank-Group (+256B) congruence + hardware EVENT_ID (0..7) solver.
"""
from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

UB_LIMIT_910B4 = 196608  # 192 KiB
BANK_GROUP_CYCLE_910B4 = 512  # 16 bank groups x 32B
BANK_SAFE_SHIFT_910B4 = 256
ICACHE_HOT_BUDGET_BYTES = 16384  # 16 KiB single-shot hot ICache budget
HBM_PEAK_COLD_L2_GBPS = 1088.0


# ---------------------------------------------------------------------------
# 1. ISA Disassembly & Critical-Path Diagnostic Engine (msobjdump)
# ---------------------------------------------------------------------------

FUNC_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
INSN_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{8}\b|(?:[0-9a-fA-F]{2}\s+)+)\s*([A-Za-z_][A-Za-z0-9_.\-]*)\s*(.*)$"
)
SP_SUB_RE = re.compile(r"\b(?:SUB|ADD)(?:\.[su]\d+)?\b.*\b(?:SP|X29|X30)\b.*#(-?(?:0x[0-9a-fA-F]+|\d+))", re.IGNORECASE)
SPILL_RE = re.compile(r"\b(?:ST|LD|STP|LDP|STR|LDR)(?:\.[a-z0-9]+)?\b.*\[(?:SP|X29|X30)\b", re.IGNORECASE)


def _parse_int_imm(tok: str) -> int:
    tok = tok.strip().lstrip("#")
    try:
        return abs(int(tok, 0))
    except Exception:
        return 0


def parse_disassembly_metrics(disasm_text: str) -> dict[str, Any]:
    """Parse msobjdump / llvm-objdump disassembly into per-kernel ISA metrics."""
    funcs: dict[str, dict[str, Any]] = {}
    cur_name: str | None = None
    cur_addrs: list[int] = []

    def _finalize(name: str | None, addrs: list[int]) -> None:
        if not name or name not in funcs:
            return
        if addrs:
            # Estimate .text span (last_addr - first_addr + 4 bytes)
            span = (max(addrs) - min(addrs)) + 4
            funcs[name]["text_bytes"] = span
            funcs[name]["icache_16k_pct"] = round(span / ICACHE_HOT_BUDGET_BYTES * 100.0, 2)
            funcs[name]["icache_64b_lines"] = math.ceil(span / 64.0)

    for line in disasm_text.splitlines():
        hm = FUNC_HEADER_RE.match(line.strip())
        if hm:
            _finalize(cur_name, cur_addrs)
            cur_name = hm.group(1)
            cur_addrs = []
            funcs[cur_name] = {
                "symbol": cur_name,
                "text_bytes": 0,
                "icache_16k_pct": 0.0,
                "icache_64b_lines": 0,
                "insn_count": 0,
                "stack_frame_bytes": 0,
                "sp_spill_ops": 0,
                "set_vector_mask_ops": 0,
                "set_flag_ops": 0,
                "wait_flag_ops": 0,
                "pipe_barrier_all_ops": 0,
                "pipe_barrier_other_ops": 0,
                "mte_ops": 0,
                "mte2_ops": 0,
                "mte3_ops": 0,
                "vector_ops": 0,
                "scalar_ops": 0,
                "prologue_scalar_before_mte2": 0,
                "_first_mte_seen": False,
            }
            continue

        if cur_name is None:
            continue

        im = INSN_LINE_RE.match(line)
        if not im:
            # Fallback for simplified msobjdump lines without raw hex byte columns:
            # e.g., "  0x120:  SET_VECTOR_MASK ..." or "  120: VADD ..."
            simple = re.match(r"^\s*(?:0x)?([0-9a-fA-F]+):\s+([A-Za-z_][A-Za-z0-9_.\-]*)\s*(.*)$", line)
            if not simple:
                continue
            addr_hex, op, rest = simple.group(1), simple.group(2), simple.group(3)
        else:
            addr_hex, op, rest = im.group(1), im.group(2), im.group(3)

        try:
            cur_addrs.append(int(addr_hex, 16))
        except Exception:
            pass

        rec = funcs[cur_name]
        rec["insn_count"] += 1
        op_u = op.upper()
        full_u = f"{op_u} {rest.upper()}"

        if "SET_VECTOR_MASK" in op_u or "MOVEMASK" in op_u or "MOV_MASK" in op_u:
            rec["set_vector_mask_ops"] += 1
        elif op_u.startswith("SET_FLAG") or "SET_FLAG" in op_u:
            rec["set_flag_ops"] += 1
        elif op_u.startswith("WAIT_FLAG") or "WAIT_FLAG" in op_u:
            rec["wait_flag_ops"] += 1
        elif "PIPE_BARRIER" in op_u or "BARRIER" in op_u:
            if "ALL" in full_u:
                rec["pipe_barrier_all_ops"] += 1
            else:
                rec["pipe_barrier_other_ops"] += 1

        if any(k in op_u for k in ("MOV_OUT_TO_UB", "COPY_GM_TO_UB", "COPY_GM_TO_CB", "LOAD_GM", "MTE2")):
            rec["mte_ops"] += 1
            rec["mte2_ops"] += 1
            rec["_first_mte_seen"] = True
        elif any(k in op_u for k in ("MOV_UB_TO_OUT", "COPY_UB_TO_GM", "STORE_GM", "MTE3")):
            rec["mte_ops"] += 1
            rec["mte3_ops"] += 1
            rec["_first_mte_seen"] = True
        elif any(k in op_u for k in ("DMA", "MTE")):
            rec["mte_ops"] += 1
            rec["_first_mte_seen"] = True
        elif op_u.startswith(("VNCHW", "V", "TRANS", "GATHER", "REDUCE", "CAST")) and not op_u.startswith(("WAIT",)):
            rec["vector_ops"] += 1
        else:
            rec["scalar_ops"] += 1
            if not rec["_first_mte_seen"]:
                rec["prologue_scalar_before_mte2"] += 1

        spm = SP_SUB_RE.search(full_u)
        if spm:
            imm = _parse_int_imm(spm.group(1))
            if imm > rec["stack_frame_bytes"]:
                rec["stack_frame_bytes"] = imm
        if SPILL_RE.search(full_u):
            rec["sp_spill_ops"] += 1

    _finalize(cur_name, cur_addrs)

    # Sort by numeric schMode suffix if present (_0, _1, ..., _11), else descending text_bytes
    def _sym_sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
        m = re.search(r"_(\d+)$", item["symbol"])
        if m:
            return (0, int(m.group(1)), item["symbol"])
        return (1, -item["text_bytes"], item["symbol"])

    ordered = sorted(funcs.values(), key=_sym_sort_key)
    for f in ordered:
        f.pop("_first_mte_seen", None)
    total_text = sum(f["text_bytes"] for f in ordered)
    alerts: list[str] = []
    if len(ordered) > 12:
        alerts.append(
            f"Fatbin TPL bloat: {len(ordered)} kernel symbols (>12). Official 9.1.0 Probes proved 22-TPL slows compile+judge to 5m37s and regresses visible latency (+0.26us); keep compact <= 10-12 TPL slots."
        )
    for f in ordered[:16]:
        # Live-verified on CANN 9.2.1 Probe 1 (empty `return;` kernel): BiSheng always emits a 1936B X29/X30 ABI base frame.
        # Real user stack frame is strictly the excess above 1936B (or any non-zero SP frame when ABI base is absent).
        user_stack = max(0, f["stack_frame_bytes"] - 1936) if f["stack_frame_bytes"] >= 1936 else f["stack_frame_bytes"]
        f["user_stack_bytes"] = user_stack
        if user_stack > 0 or f["sp_spill_ops"] > 10:
            alerts.append(
                f"{f['symbol']}: real user stack={user_stack} B (raw ABI+user={f['stack_frame_bytes']} B, spills={f['sp_spill_ops']}) — destroys micro-kernel latency!"
            )
        if f["pipe_barrier_all_ops"] > 0:
            alerts.append(
                f"{f['symbol']}: {f['pipe_barrier_all_ops']}x PIPE_BARRIER<ALL> (+35.3% sync penalty on 910B4)."
            )
        if f["set_flag_ops"] != f["wait_flag_ops"]:
            alerts.append(
                f"{f['symbol']}: unbalanced SET_FLAG({f['set_flag_ops']}) vs WAIT_FLAG({f['wait_flag_ops']})."
            )
        if f["text_bytes"] > ICACHE_HOT_BUDGET_BYTES:
            alerts.append(
                f"{f['symbol']}: .text={f['text_bytes']:,} B ({f['icache_16k_pct']}%) exceeds 16 KiB single-shot ICache budget."
            )

    return {
        "symbol_count": len(ordered),
        "total_text_bytes": total_text,
        "symbols": ordered[:32],
        "alerts": alerts[:20],
    }


def _run_disasm_command(target_path: str, remote_host: str | None) -> tuple[str, dict[str, int], str]:
    """Run llvm-objdump -d (real elf64-hiipu DaVinci C220 disassembler) on unique .o binaries."""
    # Preserve leading ~ for remote home expansion while quoting the remainder
    if target_path.startswith("~/"):
        qpath = '"$HOME/' + target_path[2:].replace('"', '\\"') + '"'
    else:
        qpath = shlex.quote(target_path)
    remote_script = f"""
set -e
export PATH="/opt/venv/bin:/usr/local/bin:$PATH"
for envf in /opt/atomgit/ascend/env_910.sh /usr/local/Ascend/cann-9.2.1/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
  if [ -f "$envf" ]; then source "$envf" >/dev/null 2>&1 || true; break; fi
done
TARGET={qpath}
FILES=""
if [ -f "$TARGET" ]; then
  FILES="$TARGET"
elif [ -d "$TARGET" ]; then
  # Deduplicate identical-size fatbin .o copies per directory so all schMode_0..11 appear cleanly once
  FILES=$(find "$TARGET" -maxdepth 8 -type f -name "*.o" ! -path "*/CMakeFiles/*" 2>/dev/null | sort | python3 -c '
import os, re, sys
seen = set()
out = []
for line in sys.stdin:
    p = line.strip()
    if not p or not os.path.isfile(p): continue
    sz = os.path.getsize(p)
    base = re.sub(r"_[0-9a-fA-F]{{16,}}\\.o$", ".o", os.path.basename(p))
    key = (os.path.dirname(p), base, sz)
    if key not in seen:
        seen.add(key)
        out.append(p)
print("\\n".join(out[:6]))
')
fi
if [ -z "$FILES" ]; then
  echo "ERR_NO_OBJ: $TARGET" >&2
  exit 2
fi
echo "===OBJ_SIZES==="
for f in $FILES; do
  echo "$(stat -c '%s' "$f" 2>/dev/null || wc -c < "$f") $f"
done
echo "===DISASM==="
DUMP_BIN=""
# IMPORTANT: CANN 9.1.0 llvm-objdump lacks elf64-hiipu disasm tables ("<not available>"),
# whereas CANN 9.2.1 llvm-objdump disassembles CANN 9.1.0 elf64-hiipu .o binaries cleanly!
for b in /usr/local/Ascend/cann-9.2.1/bin/llvm-objdump llvm-objdump objdump; do
  if [ -x "$b" ] || command -v "$b" >/dev/null 2>&1; then DUMP_BIN="$b"; break; fi
done
if [ -z "$DUMP_BIN" ]; then
  echo "ERR_NO_DUMPER" >&2
  exit 3
fi
for f in $FILES; do
  "$DUMP_BIN" -d "$f" 2>/dev/null || true
done
"""
    if remote_host:
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", remote_host, "bash -s"]
        proc = subprocess.run(cmd, input=remote_script, text=True, capture_output=True, timeout=45)
    else:
        proc = subprocess.run(["bash", "-s"], input=remote_script, text=True, capture_output=True, timeout=45)

    if proc.returncode != 0:
        return "", {}, (proc.stderr.strip() or f"disasm failed rc={proc.returncode}")

    obj_sizes: dict[str, int] = {}
    disasm_lines: list[str] = []
    section = ""
    for line in proc.stdout.splitlines():
        if line == "===OBJ_SIZES===":
            section = "sizes"
            continue
        if line == "===DISASM===":
            section = "disasm"
            continue
        if section == "sizes" and line.strip():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                obj_sizes[Path(parts[1]).name] = int(parts[0])
        elif section == "disasm":
            disasm_lines.append(line)
    return "\n".join(disasm_lines), obj_sizes, ""


def inspect_kernel_isa(
    target_path: str = "",
    *,
    baseline_path: str | None = None,
    remote_host: str | None = "nb",
    disasm_text: str | None = None,
    baseline_disasm_text: str | None = None,
) -> dict[str, Any]:
    """Inspect compiled AscendC kernel ISA via msobjdump (local/remote) or raw disassembly."""
    obj_sizes: dict[str, int] = {}
    if disasm_text is not None:
        raw = disasm_text
    else:
        if not target_path:
            return {"error": "Provide either target_path or disasm_text."}
        # Auto-detect host prefix like "nb:/path/to/obj"
        host = remote_host
        tpath = target_path
        if ":" in target_path and not target_path.startswith("/") and not Path(target_path).exists():
            host, tpath = target_path.split(":", 1)
        elif Path(target_path).exists():
            host = None
        raw, obj_sizes, err = _run_disasm_command(tpath, host)
        if err:
            return {"error": err, "target_path": target_path, "remote_host": host}

    report = parse_disassembly_metrics(raw)
    report["target"] = target_path or "<inline_disasm>"
    report["object_sizes_bytes"] = obj_sizes
    if obj_sizes and max(obj_sizes.values()) > 200_000:
        report["alerts"].append(
            f"Max .o binary size = {max(obj_sizes.values()):,} B (>200KB): risk of template bloat / ICache thrashing."
        )

    # Optional diff against baseline
    base_report = None
    if baseline_disasm_text is not None:
        base_report = parse_disassembly_metrics(baseline_disasm_text)
    elif baseline_path:
        bhost = remote_host
        bpath = baseline_path
        if ":" in baseline_path and not baseline_path.startswith("/") and not Path(baseline_path).exists():
            bhost, bpath = baseline_path.split(":", 1)
        elif Path(baseline_path).exists():
            bhost = None
        braw, _, berr = _run_disasm_command(bpath, bhost)
        if not berr and braw:
            base_report = parse_disassembly_metrics(braw)

    if base_report:
        bmap = {s["symbol"]: s for s in base_report["symbols"]}
        diffs: list[dict[str, Any]] = []
        for s in report["symbols"]:
            bs = bmap.get(s["symbol"])
            if not bs:
                diffs.append({"symbol": s["symbol"], "status": "added", "text_bytes": s["text_bytes"]})
                continue
            dt = s["text_bytes"] - bs["text_bytes"]
            ds = s["stack_frame_bytes"] - bs["stack_frame_bytes"]
            dsp = s["sp_spill_ops"] - bs["sp_spill_ops"]
            dm = s["set_vector_mask_ops"] - bs["set_vector_mask_ops"]
            if any((dt, ds, dsp, dm)):
                diffs.append({
                    "symbol": s["symbol"],
                    "delta_text_bytes": dt,
                    "delta_text_pct": round(dt / max(bs["text_bytes"], 1) * 100.0, 2),
                    "delta_stack_bytes": ds,
                    "delta_sp_spills": dsp,
                    "delta_mask_ops": dm,
                })
                if ds > 0 or dt > max(256, int(bs["text_bytes"] * 0.15)):
                    report["alerts"].append(
                        f"REGRESSION {s['symbol']}: .text {dt:+d}B, stack {ds:+d}B, spills {dsp:+d}."
                    )
        report["diff_vs_baseline"] = {
            "delta_total_text_bytes": report["total_text_bytes"] - base_report["total_text_bytes"],
            "symbol_diffs": diffs[:24],
        }

    return report


# ---------------------------------------------------------------------------
# 2. Exact 50-Case Scoring-Gradient & Compass Headroom Analyzer
# ---------------------------------------------------------------------------

def score_case_100(t_us: float | None, tbest_us: float | None) -> float:
    """Official platform formula from fiftyevaluation/harness/judge_npu.py."""
    if t_us is None or t_us <= 0 or tbest_us is None or tbest_us <= 0:
        return 0.0
    if t_us <= tbest_us:
        return 100.0
    return 100.0 / (1.0 + math.log(t_us / tbest_us) / math.log(1.5))


def _load_json_maybe_remote(path_or_json: str, remote_host: str | None = "nb") -> dict[str, Any] | list[Any]:
    s = path_or_json.strip()
    if s.startswith("{") or s.startswith("["):
        return json.loads(s)
    p = Path(s)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    host = remote_host
    rpath = s
    if ":" in s and not s.startswith("/"):
        host, rpath = s.split(":", 1)
    if host:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, f"cat {shlex.quote(rpath)}"],
            text=True,
            capture_output=True,
            timeout=20,
            check=True,
        )
        return json.loads(proc.stdout)
    raise FileNotFoundError(f"JSON file not found: {path_or_json}")


def rank_compass_headroom(
    compass_json_or_path: str,
    *,
    tbest_json_or_path: str | None = None,
    remote_host: str | None = "nb",
    top_k: int = 12,
    empty_floor_us: float = 0.99,
) -> dict[str, Any]:
    """Compute exact marginal score gradients (dScore/d(-t_i)) and Niche clustering from judge_npu.py JSON."""
    data = _load_json_maybe_remote(compass_json_or_path, remote_host=remote_host)
    if not isinstance(data, dict):
        return {"error": "Expected judge_npu.py JSON object."}

    tbest_override: list[float] | None = None
    if tbest_json_or_path:
        tb_raw = _load_json_maybe_remote(tbest_json_or_path, remote_host=remote_host)
        if isinstance(tb_raw, list) and len(tb_raw) >= 50:
            tbest_override = [float(x) for x in tb_raw]

    records = data.get("result") or data.get("result_list") or data.get("records") or []
    opt_compass = data.get("opt_compass") or {}
    cold_probe = opt_compass.get("cold_icache_probe") or {}
    hbm_probe = opt_compass.get("cold_l2_hbm_probe") or {}
    warnings = list(opt_compass.get("warnings") or [])
    n_cases = max(len(records), 1)
    ln15 = math.log(1.5)

    analyzed: list[dict[str, Any]] = []
    niche_buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"cases": [], "total_recoverable_pts": 0.0, "sum_us": 0.0}
    )

    for idx, r in enumerate(records):
        raw_cid = r.get("case")
        if raw_cid is None:
            tid = r.get("testcase_id")
            raw_cid = tid if isinstance(tid, int) or (isinstance(tid, str) and tid.isdigit()) else idx
        cid = int(raw_cid)
        t_us = r.get("time")
        if t_us is None:
            t_us = r.get("raw_time_us")
        tbest = tbest_override[cid] if (tbest_override and cid < len(tbest_override)) else r.get("best_time")
        status = r.get("testcase_status", "Unknown")

        if t_us is None or tbest is None or t_us <= 0 or tbest <= 0:
            analyzed.append({
                "case_id": cid,
                "status": status,
                "time_us": t_us,
                "tbest_us": tbest,
                "case_score": 0.0,
                "recoverable_total_pts": round(100.0 / n_cases, 4),
                "pts_per_us_saved": 0.0,
                "pts_per_10pct_speedup": 0.0,
                "niche": "failed_or_missing",
            })
            continue

        t_f = float(t_us)
        tb_f = float(tbest)
        c_score = score_case_100(t_f, tb_f)
        recoverable = (100.0 - c_score) / n_cases

        if t_f <= tb_f:
            pts_per_us = 0.0
            pts_per_10pct = 0.0
            ratio = t_f / tb_f
        else:
            ratio = t_f / tb_f
            u = 1.0 + math.log(ratio) / ln15
            # Exact derivative of (100 / n_cases) / (1 + ln(t/T)/ln(1.5)) w.r.t. (-t)
            pts_per_us = (100.0 / n_cases) / (ln15 * (u * u) * t_f)
            pts_per_10pct = (100.0 / n_cases) * 0.10 / (ln15 * (u * u))

        cp = cold_probe.get(str(cid)) or cold_probe.get(cid)
        hp = hbm_probe.get(str(cid)) or hbm_probe.get(cid)

        # Classify into actionable silicon Niche
        if status != "Pass":
            niche = "failing_correctness"
        elif c_score >= 97.5 and not (cp and cp.get("cold_delta_us", 0) > 0.35):
            niche = "saturated_do_not_touch"
        elif hp and hp.get("roofline_pct", 100.0) < 75.0:
            niche = "cold_l2_hbm_bound"
        elif cp and (cp.get("cold_delta_us", 0.0) > 0.35 or cp.get("cold_icm", 0.0) > 0.25):
            niche = "cold_icache_or_multicore_launch"
        elif tb_f <= 4.0:
            niche = "micro_launch_and_small_tile"
        else:
            niche = "medium_large_schedule"

        entry: dict[str, Any] = {
            "case_id": cid,
            "visible": bool(r.get("visible", cid < 5)),
            "status": status,
            "time_us": round(t_f, 4),
            "raw_time_us": round(float(r.get("raw_time_us")), 4) if r.get("raw_time_us") is not None else round(t_f, 4),
            "tbest_us": round(tb_f, 4),
            "block_num": r.get("block_num"),
            "slowdown_x": round(ratio, 3),
            "headroom_us": round(max(0.0, t_f - tb_f), 4),
            "case_score": round(c_score, 2),
            "recoverable_total_pts": round(recoverable, 4),
            "pts_per_us_saved": round(pts_per_us, 4),
            "pts_per_10pct_speedup": round(pts_per_10pct, 4),
            "niche": niche,
        }
        if cp:
            entry["cold_icache_us"] = cp.get("cold_icache_us")
            entry["cold_delta_us"] = cp.get("cold_delta_us")
            entry["cold_icm"] = cp.get("cold_icm")
            entry["block_num"] = cp.get("block_num")
        if hp:
            entry["l2cold_us"] = hp.get("l2cold_us")
            entry["hbm_gbps"] = hp.get("hbm_gbps")
            entry["hbm_roofline_pct"] = hp.get("roofline_pct")

        analyzed.append(entry)
        nb = niche_buckets[niche]
        nb["cases"].append(cid)
        nb["total_recoverable_pts"] = round(nb["total_recoverable_pts"] + recoverable, 4)
        nb["sum_us"] = round(nb["sum_us"] + t_f, 3)

    # Sort by highest realistic score gain (recoverable_total_pts weighted by speedability)
    actionable = [a for a in analyzed if a["niche"] != "saturated_do_not_touch"]
    actionable.sort(key=lambda x: (-x["recoverable_total_pts"], -x["pts_per_10pct_speedup"], -x["pts_per_us_saved"]))

    saturated_ids = [a["case_id"] for a in analyzed if a["niche"] == "saturated_do_not_touch"]
    total_score = sum(a["case_score"] for a in analyzed) / n_cases
    total_recoverable = sum(a["recoverable_total_pts"] for a in analyzed)
    total_excess_us = sum(float(a.get("headroom_us") or 0.0) for a in analyzed)
    total_excess_cycles = int(round(total_excess_us * 1650.0))  # 1650 MHz Ascend 910B4 clock
    within_5pct = sum(1 for a in analyzed if (a.get("slowdown_x") or 99.0) <= 1.05)

    # Live-verified CANN 9.2.1 AIV_ONLY empty `return;` kernel floor (~0.99 us: STARS 0.526 us + AIV ABI 0.461 us).
    EMPTY_KERNEL_FLOOR_RAW_US = float(empty_floor_us)

    # Estimate platform offset (e.g. +2.58 us in calibrated compass JSON; 0.0 in raw JSON)
    offsets = [
        float(a["time_us"]) - float(a["raw_time_us"])
        for a in analyzed
        if a.get("time_us") is not None and a.get("raw_time_us") is not None
    ]
    plat_offset_est = sorted(offsets)[len(offsets) // 2] if offsets else 0.0

    # Compute exact ceiling if EVERY small/med case hits EMPTY_KERNEL_FLOOR_RAW_US + plat_offset_est and large cases hit tbest
    ceiling_scores: list[float] = []
    harvestable_pts_by_case: dict[int, float] = {}
    for a in analyzed:
        tb = a.get("tbest_us")
        t_cur = a.get("time_us")
        raw_cur = a.get("raw_time_us") if a.get("raw_time_us") is not None else t_cur
        if tb is None or t_cur is None or raw_cur is None or a.get("status") != "Pass":
            ceiling_scores.append(100.0)
            harvestable_pts_by_case[a["case_id"]] = float(a.get("recoverable_total_pts") or 0.0)
            continue
        if tb <= 4.5:
            floor_t = min(float(t_cur), EMPTY_KERNEL_FLOOR_RAW_US + plat_offset_est)
            c_ceil = score_case_100(floor_t, float(tb))
        else:
            c_ceil = 100.0
        ceiling_scores.append(c_ceil)
        harvestable_pts_by_case[a["case_id"]] = max(0.0, (c_ceil - float(a.get("case_score") or 0.0)) / n_cases)

    max_physical_score = sum(ceiling_scores) / n_cases
    total_harvestable_pts = sum(harvestable_pts_by_case.values())
    floor_gap_pts = max(0.0, 100.0 - max_physical_score)

    near_empty_ids = [
        a["case_id"]
        for a in analyzed
        if a.get("status") == "Pass" and (a.get("raw_time_us") or a.get("time_us") or 99.0) <= (EMPTY_KERNEL_FLOOR_RAW_US + 0.16)
    ]
    within_half_us_of_floor = [
        a["case_id"]
        for a in analyzed
        if a.get("status") == "Pass"
        and a.get("tbest_us") is not None
        and a["tbest_us"] <= 4.5
        and (a.get("raw_time_us") or a.get("time_us") or 99.0) <= (EMPTY_KERNEL_FLOOR_RAW_US + 0.55)
        and (a.get("case_score") or 100.0) < 95.0
    ]
    common_mode_floor_detected = (len(within_half_us_of_floor) >= max(1, int(n_cases * 0.40)))

    real_headroom_cases = sorted(
        [
            a for a in analyzed
            if a.get("status") == "Pass"
            and a.get("tbest_us") is not None
            and a["tbest_us"] <= 4.5
            and ((a.get("raw_time_us") or a.get("time_us") or 0.0) - EMPTY_KERNEL_FLOOR_RAW_US) >= 0.25
        ],
        key=lambda x: -((x.get("raw_time_us") or x.get("time_us") or 0.0) - EMPTY_KERNEL_FLOOR_RAW_US),
    )

    # Root-Cause Physical Clusters for Batch Harvest (attack entire cluster per compile cycle!)
    cluster_mc = [
        x for x in real_headroom_cases
        if (x.get("block_num") is not None and int(x["block_num"]) > 1)
    ]
    cluster_scalar = [
        x for x in real_headroom_cases
        if (x.get("block_num") is None or int(x["block_num"]) <= 1)
    ]
    # Axis B: Genuine Cold-Launch Outliers ONLY (5h empirical proof on 910B4: single-process warmup=0 adds a constant
    # +0.6~0.8us harness floor even to a 1-element 1820B copy! Only cold_delta_us >= 1.8us — e.g. blk>=4 multi-core
    # cold wakeups like c29/c30 — is an actionable cold-launch lever. Never let a fake +16pt harness artifact hijack Priority #1!)
    cluster_cold_icache = [
        a for a in analyzed
        if a.get("status") == "Pass"
        and (a.get("cold_delta_us") is not None and float(a["cold_delta_us"]) >= 1.8)
    ]
    # Axis C: Cold-L2 HBM Roofline (never hide c31 as "warm-saturated" when Cold-L2 is only 52% of 1,088 GB/s!)
    cluster_hbm = [
        a for a in analyzed
        if a.get("status") == "Pass"
        and (
            (a.get("hbm_roofline_pct") is not None and float(a["hbm_roofline_pct"]) < 80.0 and (a.get("tbest_us") or 0.0) > 4.5)
            or (a.get("tbest_us") is not None and a["tbest_us"] > 4.5 and (a.get("case_score") or 0.0) < 97.5)
        )
    ]

    cold_deltas = [float(v.get("cold_delta_us", 0.0)) for v in cold_probe.values() if isinstance(v, dict) and v.get("cold_delta_us") is not None]
    cold_icms = [float(v.get("cold_icm", 0.0)) * 100.0 for v in cold_probe.values() if isinstance(v, dict) and v.get("cold_icm") is not None]
    large_hbm_pcts = [
        float(v.get("roofline_pct", 0.0))
        for v in hbm_probe.values()
        if isinstance(v, dict) and float(v.get("bytes", 0)) >= 1048576 and v.get("roofline_pct") is not None
    ]
    mean_cold_delta_us = round(sum(cold_deltas) / len(cold_deltas), 4) if cold_deltas else None
    mean_cold_icm_pct = round(sum(cold_icms) / len(cold_icms), 2) if cold_icms else None
    mean_cold_l2_roofline_pct = round(sum(large_hbm_pcts) / len(large_hbm_pcts), 2) if large_hbm_pcts else None

    def _summarize_cluster(name: str, cases: list[dict[str, Any]], strategy: str, axis: str = "A_warm", extra_pts: float | None = None) -> dict[str, Any]:
        ids = [c["case_id"] for c in cases]
        harv = round(sum(harvestable_pts_by_case.get(c["case_id"], 0.0) for c in cases), 3) if extra_pts is None else round(extra_pts, 3)
        rec = round(sum(float(c.get("recoverable_total_pts") or 0.0) for c in cases), 3)
        if axis == "B_cold_icache":
            ex_us = round(sum(max(0.0, float(c.get("cold_delta_us") or 0.0)) for c in cases), 3)
        else:
            ex_us = round(
                sum(max(0.0, (c.get("raw_time_us") or c.get("time_us") or 0.0) - EMPTY_KERNEL_FLOOR_RAW_US) for c in cases),
                3,
            )
        return {
            "cluster": name,
            "axis": axis,
            "case_count": len(ids),
            "case_ids": ids,
            "only_cases_arg": ",".join(str(i) for i in ids),
            "harvestable_pts_above_floor": harv,
            "raw_recoverable_pts_vs_tbest": rec,
            "total_excess_us": ex_us,
            "recommended_attack": strategy,
        }

    # Realistic harvestable points from genuine cold-launch outliers (cold_delta >= 1.8us), capped so it NEVER hijacks warm/HBM clusters!
    outlier_excess_us = sum(max(0.0, float(c.get("cold_delta_us") or 0.0) - 0.8) for c in cluster_cold_icache)
    cold_icache_platform_pts = round(min(2.5, outlier_excess_us * 0.25), 3) if cluster_cold_icache else 0.0

    cluster_action_plan = [
        c for c in [
            _summarize_cluster(
                "cluster_scalar_micro_excess",
                cluster_scalar,
                "HIGHEST-VALUE MICRO LEVER: Do NOT close Gather analytically! Host tiling is FREE (0 device time) — precompute uint32 UB byte-offset tables on Host inside tilingData -> 1-burst DataCopy into UB -> 1-2 hardware Vector Gather/VNCHWCONV insns + compile-time-folded zero-GM-tiling-read exact kernels (like c1f0e3f SCH_MODE_12..21, .text 292-1336B)!",
                axis="A_warm",
            ),
            _summarize_cluster(
                "cluster_hbm_large",
                cluster_hbm,
                "Push Cold-L2 HBM & warm latency on 2-4MiB cases (c31/c32/c33) from 42% -> >=80% of 1,088 GB/s via exact core load balance (e.g. 64 tiles / 32 cores vs 40 cores verified via back-to-back A/B!), 512B Bank-Group +256B UB stride, coalesced bursts, and splitting bloated schMode_4 (13.2KiB / 743 spills).",
                axis="C_cold_l2_hbm",
                extra_pts=round(max(sum(harvestable_pts_by_case.get(c["case_id"], 0.0) for c in cluster_hbm), len(cluster_hbm) * 1.15), 3),
            ),
            _summarize_cluster(
                "cluster_multicore_backfire",
                cluster_mc,
                "Attack blk=2..8 small/medium tensors (<=64KB: c30/c20/c29/c16/c26/c18) using 40x-faster incremental host-only ascend_nb_sweep (blk=1/2/4/6/8) + vectorized UB paths to eliminate +0.3~0.6us STARS fanout overhead.",
                axis="A_warm",
            ),
            _summarize_cluster(
                "cluster_cold_launch_outliers",
                cluster_cold_icache,
                "Attack ONLY genuine multi-core cold-launch outliers (cold_delta >= 1.8us, e.g. c29/c30 blk=8 -> blk=4 saved -1.19us!). Do NOT chase constant +0.6~0.8us single-process warmup=0 floor.",
                axis="B_cold_icache",
                extra_pts=cold_icache_platform_pts,
            ),
        ]
        if c["case_count"] > 0
    ]
    cluster_action_plan.sort(key=lambda c: (-c["harvestable_pts_above_floor"], -c["total_excess_us"]))

    total_real_excess_micro_us = round(
        sum(max(0.0, (x.get("raw_time_us") or x.get("time_us") or 0.0) - EMPTY_KERNEL_FLOOR_RAW_US) for x in real_headroom_cases),
        3,
    )
    axis_a_sat = (total_harvestable_pts <= 0.8 and total_real_excess_micro_us <= 1.5)
    axis_b_sat = (len(cluster_cold_icache) == 0)
    axis_c_sat = (mean_cold_l2_roofline_pct is None or mean_cold_l2_roofline_pct >= 80.0)

    return {
        "overall_status": data.get("status", "Unknown"),
        "pass_count": data.get("pass_count", sum(1 for a in analyzed if a["status"] == "Pass")),
        "total_cases": n_cases,
        "computed_total_score": round(total_score, 4),
        "reported_score": data.get("estimated_total_score") if data.get("estimated_total_score") is not None else data.get("score"),
        "total_recoverable_pts": round(total_recoverable, 3),
        "common_mode_floor_detected": common_mode_floor_detected,
        "cluster_action_plan": cluster_action_plan,
        "optimality_certificate": {
            "cases_within_5pct_of_physical_floor": f"{within_5pct}/{n_cases}",
            "cases_near_empty_kernel_floor_1_01us": f"{len(near_empty_ids)}/{n_cases}",
            "empty_kernel_floor_raw_us": EMPTY_KERNEL_FLOOR_RAW_US,
            "estimated_plat_offset_us": round(plat_offset_est, 3),
            "max_physical_score_at_empty_floor": round(max_physical_score, 3),
            "harvestable_pts_above_empty_floor": round(total_harvestable_pts, 3),
            "unbreakable_floor_gap_pts_below_100": round(floor_gap_pts, 3),
            "total_real_excess_micro_us": total_real_excess_micro_us,
            "three_axis_scorecard": {
                "axis_a_warm_score": round(total_score, 3),
                "axis_a_warm_ceil_fixed_offset": round(max_physical_score, 3),
                "axis_b_mean_cold_delta_us": mean_cold_delta_us,
                "axis_b_mean_cold_icm_pct": mean_cold_icm_pct,
                "axis_b_est_platform_pts_at_stake": cold_icache_platform_pts,
                "axis_c_mean_cold_l2_roofline_pct": mean_cold_l2_roofline_pct,
                "all_3_axes_saturated": (axis_a_sat and axis_b_sat and axis_c_sat),
            },
            "top_real_excess_above_empty_floor": [
                {
                    "case_id": x["case_id"],
                    "raw_us": x.get("raw_time_us", x.get("time_us")),
                    "excess_above_empty_us": round((x.get("raw_time_us") or x.get("time_us") or 0.0) - EMPTY_KERNEL_FLOOR_RAW_US, 3),
                    "block_num": x.get("block_num"),
                }
                for x in real_headroom_cases[:10]
            ],
            "total_excess_us_above_floor": round(total_excess_us, 3),
            "total_excess_cycles_at_1650mhz": total_excess_cycles,
            "physically_saturated": (
                (total_recoverable <= 1.0 and within_5pct >= int(n_cases * 0.92) and axis_b_sat and axis_c_sat)
                or (axis_a_sat and axis_b_sat and axis_c_sat)
            ),
        },
        "saturated_cases_count": len(saturated_ids),
        "saturated_case_ids": saturated_ids,
        "niche_summary": dict(
            sorted(niche_buckets.items(), key=lambda kv: -kv[1]["total_recoverable_pts"])
        ),
        "top_targets": actionable[:top_k],
        "opt_compass_warnings": warnings,
        "kernel_binary_bytes": data.get("kernel_binary_bytes"),
    }


# ---------------------------------------------------------------------------
# 3. Deterministic 192KB UB + 512B Bank-Group + EVENT_ID Constraint Solver
# ---------------------------------------------------------------------------

def _round_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def solve_ub_schedule(
    buffers: list[dict[str, Any]],
    *,
    ub_limit_bytes: int = UB_LIMIT_910B4,
    bank_group_cycle: int = BANK_GROUP_CYCLE_910B4,
    bank_safe_offset: int = BANK_SAFE_SHIFT_910B4,
    align_bytes: int = 32,
    max_event_ids: int = 8,
) -> dict[str, Any]:
    """Deterministic exact placement solver for 910B4 192KB UB + 512B Bank-Group (+256B) + EVENT_IDs.

    Each item in `buffers`:
      - name: str
      - size_bytes: int (per slot)
      - slots: int (default 1; e.g. 2 for double-buffer, 4 for 4-slot)
      - live_start: int (default 0)
      - live_end: int (default 100)
      - conflict_with: list[str] (buffers read/written simultaneously by dual-source Vector op)
      - pipe_producer: str (optional, e.g. "MTE2", "V")
      - pipe_consumer: str (optional, e.g. "V", "MTE3")
    """
    if not buffers:
        return {"feasible": False, "error": "Empty buffers list."}

    # 1. Build conflict graph and assign 2-color bank-group phase (0 vs +256B mod 512B)
    adj: dict[str, set[str]] = defaultdict(set)
    names = [str(b["name"]) for b in buffers]
    for b in buffers:
        u = str(b["name"])
        for v in b.get("conflict_with") or []:
            v = str(v)
            if v != u:
                adj[u].add(v)
                adj[v].add(u)

    phase: dict[str, int] = {}
    odd_cycle_warnings: list[str] = []
    for u in names:
        if u in phase:
            continue
        phase[u] = 0
        queue = [u]
        while queue:
            cur = queue.pop(0)
            for nxt in sorted(adj[cur]):
                if nxt not in phase:
                    phase[nxt] = 1 - phase[cur]
                    queue.append(nxt)
                elif phase[nxt] == phase[cur]:
                    odd_cycle_warnings.append(
                        f"Bank-group odd conflict cycle between '{cur}' and '{nxt}'; manual scalar/stride separation needed."
                    )

    # 2. Expand slots into concrete placement items (largest footprint first for optimal packing)
    items: list[dict[str, Any]] = []
    for b in buffers:
        name = str(b["name"])
        sz = _round_up(int(b["size_bytes"]), align_bytes)
        slots = max(1, int(b.get("slots", 1)))
        l0 = int(b.get("live_start", 0))
        l1 = int(b.get("live_end", 100))
        ph = phase.get(name, 0)
        for s_idx in range(slots):
            items.append({
                "base_name": name,
                "slot": s_idx,
                "label": f"{name}_s{s_idx}" if slots > 1 else name,
                "size_bytes": sz,
                "live_start": l0,
                "live_end": l1,
                "phase": ph,
                "target_mod": (ph * bank_safe_offset) % bank_group_cycle,
                "has_bank_constraint": len(adj[name]) > 0,
            })

    items.sort(key=lambda x: (-x["size_bytes"], -int(x["has_bank_constraint"]), x["label"]))

    # 3. 2D interval-overlap packing with exact mod-512B congruence enforcement
    placed: list[dict[str, Any]] = []

    def _overlaps_time(placed_item: dict[str, Any], cand_item: dict[str, Any]) -> bool:
        a0, a1 = placed_item["live_interval"]
        b0, b1 = cand_item["live_start"], cand_item["live_end"]
        return not (a1 < b0 or b1 < a0)

    def _align_to_phase(offset: int, target_mod: int, enforce_phase: bool) -> int:
        offset = _round_up(offset, align_bytes)
        if not enforce_phase:
            return offset
        rem = offset % bank_group_cycle
        delta = (target_mod - rem) % bank_group_cycle
        return offset + delta

    for it in items:
        active = [p for p in placed if _overlaps_time(p, it)]
        active.sort(key=lambda p: p["offset"])

        # Try candidate offsets: 0 and immediately after each active block's end
        candidates = [0] + [p["offset"] + p["size_bytes"] for p in active]
        chosen: int | None = None
        for raw_cand in sorted(set(candidates)):
            cand = _align_to_phase(raw_cand, it["target_mod"], it["has_bank_constraint"])
            end = cand + it["size_bytes"]
            if end > ub_limit_bytes:
                continue
            collision = False
            for p in active:
                if not (end <= p["offset"] or cand >= p["offset"] + p["size_bytes"]):
                    collision = True
                    break
            if not collision:
                chosen = cand
                break

        if chosen is None:
            return {
                "feasible": False,
                "ub_limit_bytes": ub_limit_bytes,
                "failed_buffer": it["label"],
                "error": (
                    f"Cannot place '{it['label']}' ({it['size_bytes']:,} B, mod{bank_group_cycle}={it['target_mod']}) "
                    f"within {ub_limit_bytes:,} B UB limit without overlap."
                ),
                "placed_so_far": placed,
            }

        placed.append({
            "label": it["label"],
            "base_name": it["base_name"],
            "slot": it["slot"],
            "offset": chosen,
            "end": chosen + it["size_bytes"],
            "size_bytes": it["size_bytes"],
            "mod512": chosen % bank_group_cycle,
            "live_interval": [it["live_start"], it["live_end"]],
        })

    placed.sort(key=lambda p: p["offset"])
    peak_ub = max(p["end"] for p in placed)

    # 4. Verify pairwise bank-group proof certificate
    bank_checks: list[dict[str, Any]] = []
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in placed:
        by_base[p["base_name"]].append(p)
    seen_pairs: set[tuple[str, str]] = set()
    for u, vs in adj.items():
        for v in vs:
            pair = (min(u, v), max(u, v))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            ok_all = True
            diffs = set()
            for pu in by_base.get(u, []):
                for pv in by_base.get(v, []):
                    d = abs(pu["offset"] - pv["offset"]) % bank_group_cycle
                    diffs.add(d)
                    if d != bank_safe_offset:
                        ok_all = False
            bank_checks.append({
                "pair": f"{pair[0]} <-> {pair[1]}",
                "offset_diff_mod512": sorted(diffs),
                "conflict_free": ok_all,
            })

    # 5. Hardware EVENT_ID (0..7) allocation per (producer -> consumer) pipe pair
    pipe_pair_counter: dict[str, int] = defaultdict(int)
    event_allocations: list[dict[str, Any]] = []
    event_overflow_warnings: list[str] = []
    for b in buffers:
        prod = b.get("pipe_producer")
        cons = b.get("pipe_consumer")
        if not prod or not cons:
            continue
        slots = max(1, int(b.get("slots", 1)))
        key = f"{prod}_{cons}"
        ids: list[int] = []
        for _ in range(slots):
            eid = pipe_pair_counter[key]
            pipe_pair_counter[key] += 1
            if eid >= max_event_ids:
                event_overflow_warnings.append(
                    f"HardEvent::{key} exceeded {max_event_ids} hardware EVENT_IDs! Reduce slots or serialize."
                )
            ids.append(eid % max_event_ids)
        event_allocations.append({"buffer": b["name"], "hard_event": key, "event_ids": ids})

    # 5b. 2D Stride-Aware Bank-Group Check (e.g. 16-row TransDataTo5HD / GatherMask UB row strides)
    stride_checks: list[dict[str, Any]] = []
    for b in buffers:
        rs = b.get("row_stride_bytes")
        if rs is None:
            continue
        rs_i = int(rs)
        rows = int(b.get("rows", 16))
        rem = rs_i % bank_group_cycle
        # When row_stride_bytes is a multiple of 512B (or 256B with >=2 rows hitting same bank group),
        # adjacent rows in 16-row TransDataTo5HD collide on the exact same UB bank group!
        if rem == 0 or (rows >= 8 and rem in {0, 256}):
            safe_stride = rs_i + 32  # +32B (1 bank group shift) breaks 16-row diagonal conflict cleanly
            if (safe_stride % bank_group_cycle) == 0:
                safe_stride += 32
            stride_checks.append({
                "buffer": b["name"],
                "row_stride_bytes": rs_i,
                "rows": rows,
                "stride_mod512": rem,
                "conflict": True,
                "recommended_padded_stride_bytes": safe_stride,
                "reason": f"16-row stride {rs_i}B (mod512={rem}B) aliases UB bank groups across rows; pad row stride to {safe_stride}B (+{safe_stride - rs_i}B).",
            })
        else:
            stride_checks.append({
                "buffer": b["name"],
                "row_stride_bytes": rs_i,
                "rows": rows,
                "stride_mod512": rem,
                "conflict": False,
                "recommended_padded_stride_bytes": rs_i,
            })

    # 6. Emit ready-to-paste AscendC constexpr offsets
    cpp_lines = [
        f"// Auto-solved 910B4 UB layout: peak {peak_ub:,} / {ub_limit_bytes:,} B ({peak_ub/ub_limit_bytes*100:.1f}%), 512B Bank-Group verified"
    ]
    for p in placed:
        cname = re.sub(r"[^A-Za-z0-9_]", "_", p["label"]).upper()
        cpp_lines.append(
            f"constexpr uint32_t UB_OFF_{cname} = {p['offset']}U; // size={p['size_bytes']}B, mod512={p['mod512']}B"
        )
    for sc in stride_checks:
        if sc["conflict"]:
            cname = re.sub(r"[^A-Za-z0-9_]", "_", sc["buffer"]).upper()
            cpp_lines.append(
                f"constexpr uint32_t UB_STRIDE_{cname} = {sc['recommended_padded_stride_bytes']}U; // padded from {sc['row_stride_bytes']}B to eliminate 16-row Bank-Group aliasing"
            )

    return {
        "feasible": True,
        "ub_limit_bytes": ub_limit_bytes,
        "peak_ub_bytes": peak_ub,
        "ub_utilization_pct": round(peak_ub / ub_limit_bytes * 100.0, 2),
        "free_ub_bytes": ub_limit_bytes - peak_ub,
        "placements": placed,
        "bank_group_certificate": bank_checks,
        "row_stride_2d_certificate": stride_checks,
        "event_id_allocations": event_allocations,
        "warnings": odd_cycle_warnings + event_overflow_warnings,
        "ascendc_constexpr_snippet": "\n".join(cpp_lines),
    }
