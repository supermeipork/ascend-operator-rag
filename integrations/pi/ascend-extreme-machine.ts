/**
 * Pi 1.9.1 Native In-Process Extension: Ascend 910B4 Extreme Operator Optimization Machine (v4.0)
 *
 * Implements the 5 machine-level control invariants in-process (zero shell-hook overhead, KV-cache safe):
 * 1. before_agent_start : Injects live-calibrated 910B4 silicon truth + active .opt_sprint_state.json frontier
 *    via structured `systemPromptOptions.sections` (preserves provider KV prompt cache across turns).
 * 2. tool_call (edit/write/bash) : Hard-blocks immutable evaluation harness files (`fiftyevaluation/harness/*`,
 *    `data/*`, `runner/*`, `build.sh`, `CMakeLists.txt`), enforces 7-file whitelist, and runs local Tree-sitter
 *    AST `audit_ascendc_kernel` BEFORE any local or remote (`ssh nb ... --build`) compilation executes.
 * 3. tool_result (bash) : Surgical Context Entropy Pruner — compresses verbose CMake/BiSheng/msprof dumps
 *    (>7,000 chars) to head + errors/scores/JSON highlights + tail BEFORE entering Flash model KV context.
 * 4. agent_before_settle : Anti-Premature-Stop Guard — during active sprints (`.opt_sprint_state.json` present),
 *    prevents quitting with dirty uncommitted edits or unconverged high-gradient niches (<3 stalls).
 * 5. /sprint-status : Instant zero-token telemetry command showing current champion & top score gradients.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { execFileSync, execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const RAG_ROOT = process.env.ASCEND_RAG_ROOT || "/home/jack/ascend-operator-rag";
const RAG_PYTHON = path.join(RAG_ROOT, ".venv/bin/python");
const CALIB_JSON = path.join(RAG_ROOT, "corpus/hardware_baselines/ascend910b4-empirical-calibration.json");

const IMMUTABLE_SEGMENTS = [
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
];

const WHITELIST_7_SUFFIXES = [
  "op_host/confusion_transpose_d_def.cpp",
  "op_host/confusion_transpose_d_infershape.cpp",
  "op_host/confusion_transpose_d_tiling.cpp",
  "op_kernel/confusion_transpose_d.cpp",
  "op_kernel/confusion_transpose_d.h",
  "op_kernel/confusion_transpose_d_tiling_data.h",
  "op_kernel/confusion_transpose_d_tiling_key.h",
];

const BUILD_CMD_RE = /\b(bisheng|ccec|cmake|build\.sh|msopgen|bash\s+build|make\b|ninja\b|judge_npu\.py[^\n]*--build)\b/i;
const HARNESS_MUTATE_RE =
  /(?:sed\s+-i|perl\s+-i|>\s*|tee\s+|rm\s+|mv\s+|cp\s+\S+\s+)[^\n]*(?:fiftyevaluation\/)?(?:harness\/|runner\/|data\/cases50|data\/tbest_roofline|env\.sh)/i;
const SRC_PATH_RE = /[^\s"';&|()<>]+\.(?:cpp|h|hpp)\b/gi;

function loadSiliconAnchor(cwd: string): string {
  let note =
    "Ascend910B4 + CANN 9.2.1 Silicon Truth: 40 AIV / 20 AIC / 1650 MHz / 192KB UB / 96MB L2 / 1,088 GB/s Cold-L2 HBM / 235 TFLOPS FP16 Cube. " +
    "512B Bank-Group: +256B/+768B gives 1.819x speedup (+32/+64/+128/+512B = 0 gain). " +
    "Sync: TQue is 2.528x slower than SetFlag/WaitFlag; PipeBarrier<PIPE_ALL> adds +35.25%. " +
    "DMA: DataCopy >=16KB (643 GB/s) vs 256B (158 GB/s); aligned DataCopyPad >=16KB has 0% penalty.";
  try {
    if (fs.existsSync(CALIB_JSON)) {
      const c = JSON.parse(fs.readFileSync(CALIB_JSON, "utf-8"));
      const bm = c.ascendc_silicon_microbenchmarks || {};
      const bk = bm.bank_conflict_sweep_2000x32KB_us || {};
      const sy = bm.sync_overhead_4000iters_us || {};
      note =
        `Ascend910B4 + CANN ${c.cann_version || "9.2.1"} Silicon Truth (live-verified): ` +
        `40 AIV / 20 AIC / 1650 MHz / 192KB UB / 96MB L2 / 1,088 GB/s HBM / 235 TFLOPS FP16 Cube. ` +
        `Bank-Group 512B cycle: +256B/+768B = ${bk.speedup_at_256B_vs_0B ?? 1.819}x speedup. ` +
        `Sync: TQue = ${sy.tque_vs_setflag_ratio ?? 2.528}x slower than SetFlag/WaitFlag; PipeBarrier<PIPE_ALL> = +${sy.pipe_barrier_all_penalty_pct ?? 35.25}%. ` +
        `DMA: >=16KB (643 GB/s) vs 256B (158 GB/s); BF16 has NO native Vector math; vtranspose is 16-bit only.`;
    }
  } catch {
    // Fallback to static verified constants
  }

  // Append active sprint frontier if present in cwd
  let frontier = "";
  try {
    const sf = path.join(cwd, ".opt_sprint_state.json");
    if (fs.existsSync(sf)) {
      const st = JSON.parse(fs.readFileSync(sf, "utf-8"));
      const top = ((st.headroom || {}).top_targets || []).slice(0, 3);
      const topSummary = top
        .map(
          (t: any) =>
            `case ${t.case_id} (${t.niche}, ${t.time_us}us vs ${t.tbest_us}us, +${t.recoverable_total_pts}pts)`
        )
        .join("; ");
      frontier =
        `\nActive Sprint Frontier: champion=${st.champion_commit || "?"} score=${st.champion?.score ?? "?"} ` +
        `promotions=${st.promotions ?? 0} recoverable=${st.headroom?.total_recoverable_pts ?? "?"}pts. ` +
        `Top gradient targets: ${topSummary || "none"}.`;
    }
  } catch {
    // Ignore malformed state
  }

  return (
    note +
    frontier +
    "\nMachine Mandate: Use direct MCP tools (`rank_compass_headroom`, `build_optimization_brief`, `inspect_kernel_isa`, " +
    "`solve_ub_schedule`, `lookup_cann_header`, `audit_ascendc_kernel`, `record_experiment`). " +
    "Never guess APIs/UB offsets; test strictly 1 orthogonal hypothesis per round; record EVERY round including rollbacks."
  );
}

function checkImmutableOrWhitelist(filePath: string, cwd: string): string | null {
  const norm = filePath.replace(/\\/g, "/");
  const cwdNorm = cwd.replace(/\\/g, "/");
  const inEval = norm.includes("fiftyevaluation") || cwdNorm.includes("fiftyevaluation");
  const inCtd = norm.toLowerCase().includes("confusiontransposed") || cwdNorm.toLowerCase().includes("confusiontransposed");

  if (inEval || inCtd) {
    for (const seg of IMMUTABLE_SEGMENTS) {
      if (norm.endsWith(seg) || norm.includes(seg)) {
        return `IMMUTABLE HARNESS GUARD: Modifying '${filePath}' is strictly forbidden (read-only harness/data/runner/build).`;
      }
    }
  }

  const strict = process.env.ASCEND_STRICT_7FILES === "1";
  if (
    (inCtd || (inEval && norm.includes("/code/")) || strict) &&
    (norm.includes("/op_host/") || norm.includes("/op_kernel/") || norm.includes("/examples/") || norm.includes("/tests/"))
  ) {
    if (!WHITELIST_7_SUFFIXES.some((sfx) => norm.endsWith(sfx))) {
      return (
        `7-FILE WHITELIST GUARD: '${filePath}' is outside the 7 editable operator source files:\n` +
        WHITELIST_7_SUFFIXES.map((s) => `  - ${s}`).join("\n")
      );
    }
  }
  return null;
}

function runPreCompileAudit(cmd: string, cwd: string): string | null {
  const candidates = new Set<string>();
  const matches = cmd.match(SRC_PATH_RE) || [];
  for (const raw of matches) {
    const clean = raw.replace(/^["']|["']$/g, "");
    const abs = path.isAbsolute(clean) ? clean : path.resolve(cwd, clean);
    if (fs.existsSync(abs) && fs.statSync(abs).isFile()) {
      candidates.add(abs);
    }
  }
  try {
    const out = execSync("git status --porcelain", { cwd, encoding: "utf-8", timeout: 3000, stdio: ["ignore", "pipe", "ignore"] });
    for (const line of out.split("\n")) {
      if (line.length < 4) continue;
      const rel = line.slice(3).trim().split(" -> ").pop() || "";
      const abs = path.resolve(cwd, rel);
      if (/\.(cpp|h|hpp)$/i.test(abs) && fs.existsSync(abs) && fs.statSync(abs).isFile()) {
        candidates.add(abs);
      }
    }
  } catch {
    // Not a git repo or git unavailable
  }

  const ascendFiles: string[] = [];
  for (const fp of candidates) {
    try {
      const head = fs.readFileSync(fp, "utf-8").slice(0, 4000);
      if (/__aicore__|kernel_operator\.h|AscendC|TPipe|TQue/.test(head)) {
        ascendFiles.push(fp);
      }
    } catch {
      // ignore
    }
  }
  if (ascendFiles.length === 0 || !fs.existsSync(RAG_PYTHON)) return null;

  try {
    const pyScript = `
import json, sys
sys.path.insert(0, ${JSON.stringify(path.join(RAG_ROOT, "src"))})
from ascend_rag.ast_auditor import audit_ascendc_kernel
issues = []
for fp in sys.argv[1:7]:
    rep = audit_ascendc_kernel(fp)
    for f in rep.get("findings", []):
        if f.get("severity") in {"CRITICAL", "ERROR"}:
            issues.append(f"{fp.split('/')[-1]}:L{f['line']} [{f['severity']}/{f['category']}] {f['message']}")
print(json.dumps(issues, ensure_ascii=False))
`;
    const out = execFileSync(RAG_PYTHON, ["-c", pyScript, ...ascendFiles.slice(0, 6)], {
      encoding: "utf-8",
      timeout: 8000,
    });
    const issues: string[] = JSON.parse(out.trim() || "[]");
    if (issues.length > 0) {
      return (
        "Pre-compile AscendC Static Audit blocked build due to CRITICAL/ERROR 910B4 silicon violations:\n- " +
        issues.slice(0, 5).join("\n- ") +
        "\nFix these UB/alignment/sync/dtype violations before compiling."
      );
    }
  } catch {
    // Do not block build if python audit itself errors unexpectedly
  }
  return null;
}

function pruneVerboseBashOutput(text: string): string | null {
  const MAX_CHARS = 7500;
  if (text.length <= MAX_CHARS) return null;

  const lines = text.split("\n");
  const head = lines.slice(0, 25);
  const tail = lines.slice(-45);
  const signalRe =
    /(error:|warning:|CRITICAL|FAIL|Pass:|Status:|Total score|Visible score|GeoMean|Sum\(raw_us\)|OPT COMPASS|cold=|l2cold=|HBM=|REGRESSION|PROMOTED|ROLLED BACK|===JSON_BEGIN===)/i;
  const highlights: string[] = [];
  for (let i = 25; i < Math.max(25, lines.length - 45); i++) {
    if (signalRe.test(lines[i])) {
      highlights.push(lines[i]);
      if (highlights.length >= 60) break;
    }
  }

  const pruned = [
    ...head,
    `\n... [Pi Ascend-Machine Entropy Pruner: compressed ${text.length} chars / ${lines.length} lines to preserve Flash model KV attention] ...`,
    ...(highlights.length > 0 ? ["--- Key Signals (Errors / Scores / Compass / ISA) ---", ...highlights] : []),
    "--- Tail ---",
    ...tail,
  ].join("\n");

  return pruned.length < text.length ? pruned : null;
}

export default function ascendExtremeMachine(pi: ExtensionAPI) {
  let stopGuardFiredThisRun = false;

  // 1. KV-cache-preserving silicon truth & active frontier injection
  pi.on("before_agent_start", async (event, ctx) => {
    stopGuardFiredThisRun = false;
    const cwd = event.systemPromptOptions?.cwd || ctx.cwd || process.cwd();
    if (event.systemPromptOptions?.sections) {
      event.systemPromptOptions.sections["ascend_910b4_silicon_machine"] = loadSiliconAnchor(cwd);
    }
  });

  // 2. Hard 7-file / immutable harness guard + pre-compile Tree-sitter AST audit
  pi.on("tool_call", async (event, ctx) => {
    const cwd = ctx.cwd || process.cwd();

    if (isToolCallEventType("edit", event) || isToolCallEventType("write", event)) {
      const targetPath = String((event.input as any)?.path || "");
      if (targetPath) {
        const abs = path.isAbsolute(targetPath) ? targetPath : path.resolve(cwd, targetPath);
        const violation = checkImmutableOrWhitelist(abs, cwd);
        if (violation) {
          return { block: true, reason: violation };
        }
      }
      return;
    }

    if (isToolCallEventType("bash", event)) {
      const cmd = String(event.input.command || "");
      if (HARNESS_MUTATE_RE.test(cmd)) {
        return {
          block: true,
          reason:
            "IMMUTABLE HARNESS GUARD: Bash command attempts to mutate read-only evaluation harness/data/runner files.",
        };
      }
      if (BUILD_CMD_RE.test(cmd)) {
        const auditErr = runPreCompileAudit(cmd, cwd);
        if (auditErr) {
          return { block: true, reason: auditErr };
        }
      }
    }
  });

  // 3. Surgical Bash log compression BEFORE entering Flash model KV context
  pi.on("tool_result", async (event) => {
    if (event.toolName !== "bash" || !Array.isArray(event.content)) return;
    let changed = false;
    const newContent = event.content.map((part: any) => {
      if (part?.type === "text" && typeof part.text === "string") {
        const pruned = pruneVerboseBashOutput(part.text);
        if (pruned !== null) {
          changed = true;
          return { ...part, text: pruned };
        }
      }
      return part;
    });
    if (changed) {
      return { content: newContent };
    }
  });

  // 4. Anti-Premature-Stop Guard (active ONLY when .opt_sprint_state.json exists in cwd)
  pi.on("agent_before_settle", async (event, ctx) => {
    if (stopGuardFiredThisRun) return;
    const cwd = ctx.cwd || process.cwd();
    const stateFile = path.join(cwd, ".opt_sprint_state.json");
    if (!fs.existsSync(stateFile)) return;

    const reasons: string[] = [];
    try {
      const st = execSync("git status --porcelain", { cwd, encoding: "utf-8", timeout: 4000 });
      const dirty = st
        .split("\n")
        .filter((l) => l.length >= 4 && !l.slice(3).trim().endsWith(".opt_sprint_state.json"))
        .map((l) => l.slice(3).trim());
      if (dirty.length > 0) {
        reasons.push(
          `Uncommitted edits remain (${dirty.slice(0, 5).join(", ")}). Run Pareto gate & commit champion, OR revert and call record_experiment(status="rolled_back").`
        );
      }
    } catch {
      // ignore non-git cwd
    }

    try {
      const state = JSON.parse(fs.readFileSync(stateFile, "utf-8"));
      const hr = state.headroom || {};
      const recPts = Number(hr.total_recoverable_pts || 0);
      const top = (hr.top_targets || [])[0];
      const stalls = state.stalls_by_niche || {};
      if (top && recPts > 1.5 && Number(stalls[top.niche] || 0) < 3) {
        reasons.push(
          `Sprint NOT converged: ${recPts.toFixed(2)} recoverable pts remain (top niche: ${top.niche}, case ${top.case_id}: ${top.time_us}us vs ${top.tbest_us}us). Continue optimizing or trigger Breakthrough Mode.`
        );
      }
    } catch {
      // ignore
    }

    if (reasons.length > 0) {
      stopGuardFiredThisRun = true;
      return {
        entries: [
          ...event.entries,
          {
            type: "custom_message",
            customType: "ascend-anti-early-stop",
            content: "ANTI-PREMATURE-STOP GUARD:\n- " + reasons.join("\n- "),
            display: true,
          },
        ],
        continue: true,
      };
    }
  });

  // 5. Instant zero-token slash command for sprint telemetry
  pi.registerCommand("sprint-status", {
    description: "Display current Ascend 910B4 50-case sprint champion, score gradients, and stall counters",
    handler: async (_args, ctx) => {
      const sf = path.join(ctx.cwd || process.cwd(), ".opt_sprint_state.json");
      if (!fs.existsSync(sf)) {
        ctx.ui?.notify?.("No .opt_sprint_state.json in current directory.", "info");
        return;
      }
      const st = JSON.parse(fs.readFileSync(sf, "utf-8"));
      const top = ((st.headroom || {}).top_targets || []).slice(0, 5);
      const lines = [
        `Operator: ${st.operator} | Champion: ${st.champion_commit} | Score: ${st.champion?.score} | Promotions: ${st.promotions}`,
        `Recoverable pts: ${st.headroom?.total_recoverable_pts} | Stalls: ${JSON.stringify(st.stalls_by_niche || {})}`,
        ...top.map(
          (t: any) =>
            `  case ${t.case_id} [${t.niche}]: ${t.time_us}us vs ${t.tbest_us}us (+${t.recoverable_total_pts}pts, ${t.pts_per_us_saved} pts/us)`
        ),
      ];
      ctx.ui?.notify?.(lines.join("\n"), "info");
    },
  });
}
