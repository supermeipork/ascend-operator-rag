/**
 * Pi 1.9.1 Native In-Process Extension: Ascend 910B4 Extreme Operator Optimization Machine (v4.1)
 *
 * Built specifically for daily interactive `wsl -> pi` extreme operator sprints (50-case 910B4 + fiftyevaluation):
 * 1. before_agent_start      : KV-cache-preserving silicon truth + active sprint frontier injection.
 * 2. tool_call               : Hard 7-file whitelist + immutable harness lock + pre-compile Tree-sitter AST audit.
 * 3. tool_result             : Surgical Bash stdout entropy pruner (protects Flash model KV attention).
 * 4. agent_before_settle     : Automatic work2api 503/quota multi-model failover (keeping thinking=max)
 *                              + Anti-Premature-Stop Guard during active sprints.
 * 5. Native Atomic Tools     : `ascend_nb_eval` (4-stage funnel on nb + Pareto check) &
 *                              `ascend_git_verdict` (atomic git promote/rollback + mandatory RAG Tabu write-back).
 * 6. Interactive TUI Helpers : Live footer status bar, `/sprint-status`, `/sprint-failover`, `/sprint-go`.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { execFileSync, execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const RAG_ROOT = process.env.ASCEND_RAG_ROOT || "/home/jack/ascend-operator-rag";
const RAG_PYTHON = path.join(RAG_ROOT, ".venv/bin/python");
const CALIB_JSON = path.join(RAG_ROOT, "corpus/hardware_baselines/ascend910b4-empirical-calibration.json");
const DEFAULT_REMOTE_HOST = process.env.ASCEND_REMOTE_HOST || "nb";
const DEFAULT_REMOTE_EVAL_DIR = process.env.ASCEND_REMOTE_EVAL_DIR || "~/fiftyevaluation";

// Ordered work2api failover ring (all configured with thinkingLevelMap -> max)
const FAILOVER_RING: Array<[string, string]> = [
  ["work2api", "workbuddy/deepseek-v4.1-flash-sg"],
  ["work2api", "workbuddy/minimax-m4"],
  ["work2api", "kimi-k3.1-pro"],
  ["work2api", "workbuddy/max-model"],
];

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
const TRANSIENT_POOL_ERR_RE = /(503|429|quota_exhausted|account_unavailable|rate.?limit|overloaded|capacity)/i;

function loadSiliconAnchor(cwd: string): string {
  let note =
    "Ascend910B4 + CANN 9.2.1 Silicon Truth (live-verified): 40 AIV / 20 AIC / 1650 MHz / 192KB UB / 96MB L2 / 1,088 GB/s Cold-L2 HBM / 235 TFLOPS FP16 Cube. " +
    "512B Bank-Group: +256B/+768B = 1.819x speedup (+32/+64/+128/+512B = 0 gain). " +
    "Sync: TQue = 2.528x slower than SetFlag/WaitFlag; PipeBarrier<PIPE_ALL> = +35.25%. " +
    "DMA: >=16KB (643 GB/s) vs 256B (158 GB/s); BF16 has NO native Vector math; vtranspose is 16-bit only.";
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
    // fallback
  }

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
    // ignore
  }

  return (
    note +
    frontier +
    "\nMachine Mandate: Prefer atomic tools `ascend_nb_eval` (4-stage funnel on nb) and `ascend_git_verdict` " +
    "(promote/rollback + RAG Tabu write-back), alongside direct MCP tools (`rank_compass_headroom`, " +
    "`build_optimization_brief`, `inspect_kernel_isa`, `solve_ub_schedule`, `lookup_cann_header`, `audit_ascendc_kernel`). " +
    "Test strictly 1 orthogonal hypothesis per round; never overfit input values."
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

function getModifiedGitFiles(cwd: string): string[] {
  try {
    const out = execSync("git status --porcelain", { cwd, encoding: "utf-8", timeout: 4000, stdio: ["ignore", "pipe", "ignore"] });
    return out
      .split("\n")
      .filter((l) => l.length >= 4)
      .map((l) => (l.slice(3).trim().split(" -> ").pop() || "").replace(/^"|"$/g, ""))
      .filter((rel) => rel && !rel.startsWith(".opt_"));
  } catch {
    return [];
  }
}

function runPreCompileAudit(cmd: string, cwd: string): string | null {
  const candidates = new Set<string>();
  const matches = cmd.match(SRC_PATH_RE) || [];
  for (const raw of matches) {
    const clean = raw.replace(/^["']|["']$/g, "");
    const abs = path.isAbsolute(clean) ? clean : path.resolve(cwd, clean);
    if (fs.existsSync(abs) && fs.statSync(abs).isFile()) candidates.add(abs);
  }
  for (const rel of getModifiedGitFiles(cwd)) {
    const abs = path.resolve(cwd, rel);
    if (/\.(cpp|h|hpp)$/i.test(abs) && fs.existsSync(abs) && fs.statSync(abs).isFile()) {
      candidates.add(abs);
    }
  }

  const ascendFiles: string[] = [];
  for (const fp of candidates) {
    try {
      const head = fs.readFileSync(fp, "utf-8").slice(0, 4000);
      if (/__aicore__|kernel_operator\.h|AscendC|TPipe|TQue/.test(head)) ascendFiles.push(fp);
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
    // non-fatal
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

function refreshFooterStatus(ctx: any) {
  try {
    const cwd = ctx.cwd || process.cwd();
    const mId = ctx.model ? `${ctx.model.id}` : "no-model";
    const th = ctx.thinkingLevel || "max";
    let sprintPart = "idle";
    const sf = path.join(cwd, ".opt_sprint_state.json");
    if (fs.existsSync(sf)) {
      const st = JSON.parse(fs.readFileSync(sf, "utf-8"));
      const top = ((st.headroom || {}).top_targets || [])[0];
      sprintPart = `score=${st.champion?.score ?? "?"} prom=${st.promotions ?? 0}${top ? ` top=c${top.case_id}(${top.niche})` : ""}`;
    }
    ctx.ui?.setStatus?.("ascend-machine", `910B4 v4.1 | ${mId}:${th} | ${sprintPart}`);
  } catch {
    // ignore in non-TUI mode
  }
}

export default function ascendExtremeMachine(pi: ExtensionAPI) {
  let stopGuardFiredThisRun = false;
  let failoversThisRun = 0;
  let lastRunErrorMsg = "";

  // Footer status tracking
  pi.on("session_start", async (_event, ctx) => refreshFooterStatus(ctx));
  pi.on("model_select", async (_event, ctx) => refreshFooterStatus(ctx));
  pi.on("thinking_level_select", async (_event, ctx) => refreshFooterStatus(ctx));

  // Capture last assistant errorMessage from low-level run so agent_before_settle can trigger failover
  pi.on("agent_end", async (event) => {
    lastRunErrorMsg = "";
    const msgs: any[] = Array.isArray((event as any).messages) ? (event as any).messages : [];
    const lastA = [...msgs].reverse().find((m) => m?.role === "assistant");
    if (lastA?.errorMessage) {
      lastRunErrorMsg = String(lastA.errorMessage);
    }
  });

  // 1. KV-cache-preserving silicon truth & active frontier injection
  pi.on("before_agent_start", async (event, ctx) => {
    stopGuardFiredThisRun = false;
    failoversThisRun = 0;
    lastRunErrorMsg = "";
    const cwd = event.systemPromptOptions?.cwd || ctx.cwd || process.cwd();
    if (event.systemPromptOptions?.sections) {
      event.systemPromptOptions.sections["ascend_910b4_silicon_machine"] = loadSiliconAnchor(cwd);
    }
    refreshFooterStatus(ctx);
  });

  // 2. Hard 7-file / immutable harness guard + pre-compile Tree-sitter AST audit
  pi.on("tool_call", async (event, ctx) => {
    const cwd = ctx.cwd || process.cwd();

    if (isToolCallEventType("edit", event) || isToolCallEventType("write", event)) {
      const targetPath = String((event.input as any)?.path || "");
      if (targetPath) {
        const abs = path.isAbsolute(targetPath) ? targetPath : path.resolve(cwd, targetPath);
        const violation = checkImmutableOrWhitelist(abs, cwd);
        if (violation) return { block: true, reason: violation };
      }
      return;
    }

    if (isToolCallEventType("bash", event)) {
      const cmd = String(event.input.command || "");
      if (HARNESS_MUTATE_RE.test(cmd)) {
        return {
          block: true,
          reason: "IMMUTABLE HARNESS GUARD: Bash command attempts to mutate read-only evaluation harness/data/runner files.",
        };
      }
      if (BUILD_CMD_RE.test(cmd)) {
        const auditErr = runPreCompileAudit(cmd, cwd);
        if (auditErr) return { block: true, reason: auditErr };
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
    if (changed) return { content: newContent };
  });

  // 4. Automatic work2api 503/quota failover + Anti-Premature-Stop Guard
  pi.on("agent_before_settle", async (event, ctx) => {
    // 4a. Detect transient 503 / quota_exhausted captured in agent_end and auto-failover!
    const entries: any[] = Array.isArray(event.entries) ? event.entries : [];
    const errMsg = lastRunErrorMsg;

    if (errMsg && TRANSIENT_POOL_ERR_RE.test(errMsg) && failoversThisRun < FAILOVER_RING.length - 1) {
      lastRunErrorMsg = "";
      const curId = ctx.model?.id || "";
      const curIdx = FAILOVER_RING.findIndex(([, mid]) => mid === curId);
      for (let step = 1; step < FAILOVER_RING.length; step++) {
        const [prov, mid] = FAILOVER_RING[(curIdx + step + FAILOVER_RING.length) % FAILOVER_RING.length];
        const nextModel = ctx.modelRegistry?.find?.(prov, mid);
        if (nextModel) {
          const ok = await pi.setModel(nextModel);
          if (ok) {
            try {
              pi.setThinkingLevel("max");
            } catch {
              // ignore if model caps below max
            }
            failoversThisRun += 1;
            ctx.ui?.notify?.(`[Auto-Failover] ${curId} hit 503/quota -> switched to ${prov}/${mid} (thinking=max)`, "warning");
            refreshFooterStatus(ctx);
            return {
              entries: [
                ...entries,
                {
                  type: "custom_message",
                  customType: "ascend-auto-failover",
                  content: `[Auto-Failover] Previous model (${curId}) returned quota/503. Switched seamlessly to ${prov}/${mid} (thinking=max). Continue the current step immediately.`,
                  display: true,
                },
              ],
              continue: true,
            };
          }
        }
      }
    }

    // 4b. Anti-Premature-Stop Guard (active ONLY when .opt_sprint_state.json exists in cwd)
    if (stopGuardFiredThisRun) return;
    const cwd = ctx.cwd || process.cwd();
    const stateFile = path.join(cwd, ".opt_sprint_state.json");
    if (!fs.existsSync(stateFile)) return;

    const reasons: string[] = [];
    const dirty = getModifiedGitFiles(cwd);
    if (dirty.length > 0) {
      reasons.push(
        `Uncommitted edits remain (${dirty.slice(0, 5).join(", ")}). Call \`ascend_nb_eval\` + \`ascend_git_verdict\` (promote or rollback) before stopping.`
      );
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
          ...entries,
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

  // 5. Native Atomic Tool #1: `ascend_nb_eval` (4-Stage Funnel on nb + Headroom + Pareto Verdict)
  pi.registerTool({
    name: "ascend_nb_eval",
    label: "Ascend 910B4 Eval Funnel",
    description:
      "Atomic 4-stage hardware evaluation funnel on Ascend 910B4 (nb): " +
      "(0) enforces 7-file whitelist + Tree-sitter AST audit, (1) rsyncs 7 files to nb, " +
      "(2/3) runs check_submit.py + judge_npu.py (fast --only OR full --opt-compass --calibrate-floor + optional multiseed), " +
      "computes exact score gradients via rank_compass_headroom & Pareto comparison vs champion, and saves .opt_last_eval.json.",
    parameters: Type.Object({
      mode: Type.Union([Type.Literal("fast"), Type.Literal("compass")], {
        description: "'fast' for niche subset (--only), 'compass' for full 50-case --opt-compass --calibrate-floor",
      }),
      only_cases: Type.Optional(Type.String({ description: "Comma-separated case IDs for fast mode (e.g. '31,32,33')" })),
      remote_eval_dir: Type.Optional(Type.String({ description: "Remote fiftyevaluation path on nb (default: ~/fiftyevaluation)" })),
      remote_host: Type.Optional(Type.String({ description: "SSH host alias (default: nb)" })),
      skip_build: Type.Optional(Type.Boolean({ description: "Skip --build if binary is already compiled" })),
      run_multiseed: Type.Optional(Type.Boolean({ description: "Also run 50x4 multiseed correctness gate" })),
    }),
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const cwd = ctx.cwd || process.cwd();
      const host = params.remote_host || DEFAULT_REMOTE_HOST;
      const rdir = params.remote_eval_dir || DEFAULT_REMOTE_EVAL_DIR;

      // Stage 0: Whitelist + Static AST Audit
      const modified = getModifiedGitFiles(cwd);
      const illegal = modified.filter((rel) => !WHITELIST_7_SUFFIXES.some((sfx) => rel.replace(/\\/g, "/").endsWith(sfx)));
      if (illegal.length > 0) {
        return {
          content: [{ type: "text", text: JSON.stringify({ verdict: "REJECT_WHITELIST", illegal_files: illegal }, null, 2) }],
          details: {},
        };
      }
      const auditErr = runPreCompileAudit("bisheng", cwd);
      if (auditErr) {
        return {
          content: [{ type: "text", text: JSON.stringify({ verdict: "REJECT_STATIC_AUDIT", reason: auditErr }, null, 2) }],
          details: {},
        };
      }

      // Run Python helper for rsync + remote judge + headroom + Pareto check
      const helperPy = `
import json, os, shlex, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(path.join(RAG_ROOT, "src"))})
from ascend_rag.silicon_engines import rank_compass_headroom

cwd = Path(${JSON.stringify(cwd)})
host = ${JSON.stringify(host)}
rdir = ${JSON.stringify(rdir)}
mode = ${JSON.stringify(params.mode)}
only_cases = ${JSON.stringify(params.only_cases || "")}
skip_build = ${params.skip_build ? "True" : "False"}
run_ms = ${params.run_multiseed ? "True" : "False"}
wl = ${JSON.stringify(WHITELIST_7_SUFFIXES)}

for rel in wl:
    src = cwd / rel
    if src.is_file():
        dst = f"{host}:{rdir.rstrip('/')}/code/{rel}"
        r = subprocess.run(["rsync", "-az", "-e", "ssh -o BatchMode=yes", str(src), dst], text=True, capture_output=True, timeout=30)
        if r.returncode != 0:
            print(json.dumps({"verdict": "ERROR_RSYNC", "file": rel, "stderr": r.stderr[-400:]}))
            sys.exit(0)

out_json = f"/tmp/pi_eval_{int(time.time())}.json"
flags = ["--out-json", out_json]
if not skip_build:
    flags.append("--build")
if mode == "compass":
    flags.extend(["--opt-compass", "--calibrate-floor"])
if only_cases:
    flags.extend(["--only", only_cases])

ms_cmd = "python3 harness/check_submit.py"
if run_ms:
    ms_cmd += " && ( [ ! -f harness/multiseed_gate.py ] || python3 harness/multiseed_gate.py )"

script = f"""
set -euo pipefail
cd {rdir}
source env.sh
{ms_cmd}
python3 harness/judge_npu.py {' '.join(shlex.quote(x) for x in flags)}
echo "===JSON_BEGIN==="
cat {shlex.quote(out_json)}
echo ""
echo "===JSON_END==="
rm -f {shlex.quote(out_json)}
"""
p = subprocess.run(["ssh", "-o", "BatchMode=yes", host, "bash -s"], input=script, text=True, capture_output=True, timeout=600)
if "===JSON_BEGIN===" not in p.stdout:
    print(json.dumps({"verdict": "ERROR_REMOTE_EVAL", "rc": p.returncode, "stdout_tail": p.stdout[-1200:], "stderr_tail": p.stderr[-800:]}, ensure_ascii=False))
    sys.exit(0)

raw = p.stdout.split("===JSON_BEGIN===", 1)[1].split("===JSON_END===", 1)[0].strip()
data = json.loads(raw)
(cwd / ".opt_last_eval.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
hr = rank_compass_headroom(raw)

verdict = "EVAL_OK"
pareto_note = "no baseline champion yet (call ascend_git_verdict promote to set baseline)"
sf = cwd / ".opt_sprint_state.json"
if sf.is_file() and mode == "compass":
    st = json.loads(sf.read_text(encoding="utf-8"))
    champ = st.get("champion") or {}
    if data.get("status") != "Pass":
        verdict = "REJECT_FAIL"
        pareto_note = f"status={data.get('status')}"
    elif champ.get("score") is not None:
        gain = float(data.get("score", 0)) - float(champ.get("score", 0))
        c_cold = (data.get("opt_compass") or {}).get("cold_icache_probe") or {}
        b_cold = (champ.get("opt_compass") or {}).get("cold_icache_probe") or {}
        worst_b = max((float(c_cold[k].get("cold_icache_us",0)) - float(b_cold[k].get("cold_icache_us",0)) for k in c_cold if k in b_cold), default=0.0)
        c_hbm = (data.get("opt_compass") or {}).get("cold_l2_hbm_probe") or {}
        b_hbm = (champ.get("opt_compass") or {}).get("cold_l2_hbm_probe") or {}
        worst_c = max((float(b_hbm[k].get("roofline_pct",0)) - float(c_hbm[k].get("roofline_pct",0)) for k in c_hbm if k in b_hbm), default=0.0)
        if gain >= 0.05 and worst_b <= 0.08 and worst_c <= 1.5:
            verdict = "PROMOTE_READY"
            pareto_note = f"score {champ['score']:.2f} -> {data['score']:.2f} ({gain:+.3f}), passB_delta={worst_b:+.3f}us, passC_drop={worst_c:+.2f}%"
        else:
            verdict = "REJECT_PARETO"
            pareto_note = f"gain={gain:+.3f} (need >=+0.05), passB_delta={worst_b:+.3f}us (<=+0.08), passC_drop={worst_c:+.2f}% (<=1.5%)"

out = {
    "verdict": verdict,
    "mode": mode,
    "status": data.get("status"),
    "pass_count": data.get("pass_count"),
    "score": data.get("score"),
    "pareto_note": pareto_note,
    "total_recoverable_pts": hr.get("total_recoverable_pts"),
    "saturated_count": hr.get("saturated_cases_count"),
    "top_5_targets": (hr.get("top_targets") or [])[:5],
    "opt_compass_warnings": hr.get("opt_compass_warnings"),
    "kernel_binary_bytes": data.get("kernel_binary_bytes"),
}
print(json.dumps(out, ensure_ascii=False, indent=2))
`;
      try {
        const res = execFileSync(RAG_PYTHON, ["-c", helperPy], { encoding: "utf-8", timeout: 620000 });
        return { content: [{ type: "text", text: res.trim() }], details: {} };
      } catch (err: any) {
        return {
          content: [{ type: "text", text: `ascend_nb_eval failed: ${String(err?.stderr || err?.message || err).slice(0, 800)}` }],
          details: {},
        };
      }
    },
  });

  // 6. Native Atomic Tool #2: `ascend_git_verdict` (Atomic Promote / Rollback + Mandatory RAG Write-Back)
  pi.registerTool({
    name: "ascend_git_verdict",
    label: "Ascend Git & RAG Verdict",
    description:
      "Atomically promote a verified champion (git commit + update .opt_sprint_state.json + record_experiment success) " +
      "OR rollback a failed/regressive patch (git checkout -- . + resync champion to nb + increment niche stalls + record_experiment rolled_back).",
    parameters: Type.Object({
      action: Type.Union([Type.Literal("promote"), Type.Literal("rollback")]),
      operator: Type.Optional(Type.String({ description: "Operator name (default: ConfusionTransposeD)" })),
      niche: Type.String({ description: "Target Niche name (e.g. micro_launch_and_small_tile, cold_l2_hbm_bound, ROT)" }),
      hypothesis: Type.String({ description: "Concise description of the single hypothesis tested in this round" }),
      failure_reason: Type.Optional(Type.String({ description: "Exact failure/regression reason when action='rollback'" })),
      remote_eval_dir: Type.Optional(Type.String({ description: "Remote fiftyevaluation path on nb (default: ~/fiftyevaluation)" })),
      remote_host: Type.Optional(Type.String({ description: "SSH host alias (default: nb)" })),
    }),
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const cwd = ctx.cwd || process.cwd();
      const opName = params.operator || "ConfusionTransposeD";
      const host = params.remote_host || DEFAULT_REMOTE_HOST;
      const rdir = params.remote_eval_dir || DEFAULT_REMOTE_EVAL_DIR;

      const helperPy = `
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(path.join(RAG_ROOT, "src"))})
from ascend_rag.service import AscendRAGService
from ascend_rag.silicon_engines import rank_compass_headroom

cwd = Path(${JSON.stringify(cwd)})
action = ${JSON.stringify(params.action)}
op = ${JSON.stringify(opName)}
niche = ${JSON.stringify(params.niche)}
hyp = ${JSON.stringify(params.hypothesis)}
fail = ${JSON.stringify(params.failure_reason || "")}
host = ${JSON.stringify(host)}
rdir = ${JSON.stringify(rdir)}
wl = ${JSON.stringify(WHITELIST_7_SUFFIXES)}

sf = cwd / ".opt_sprint_state.json"
state = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else {"operator": op, "promotions": 0, "stalls_by_niche": {}, "history": []}
last_eval_path = cwd / ".opt_last_eval.json"
last_eval = json.loads(last_eval_path.read_text(encoding="utf-8")) if last_eval_path.is_file() else None

if action == "promote":
    if not last_eval:
        print(json.dumps({"ok": False, "error": "No .opt_last_eval.json found. Run ascend_nb_eval(mode='compass') first."}))
        sys.exit(0)
    changed = [f for f in wl if (cwd / f).is_file()]
    subprocess.run(["git", "add"] + changed, cwd=str(cwd), check=False)
    msg = f"opt({niche}): score={last_eval.get('score')} | {hyp[:72]}"
    subprocess.run(["git", "commit", "-m", msg], cwd=str(cwd), check=False)
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(cwd), text=True).strip()
    state["operator"] = op
    state["champion_commit"] = head
    state["champion"] = last_eval
    state["headroom"] = rank_compass_headroom(json.dumps(last_eval))
    state["promotions"] = int(state.get("promotions", 0)) + 1
    state.setdefault("stalls_by_niche", {})[niche] = 0
    rec_status = "success"
else:
    subprocess.run(["git", "checkout", "--", "."], cwd=str(cwd), check=False)
    for rel in wl:
        src = cwd / rel
        if src.is_file():
            subprocess.run(["rsync", "-az", "-e", "ssh -o BatchMode=yes", str(src), f"{host}:{rdir.rstrip('/')}/code/{rel}"], check=False, capture_output=True)
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(cwd), text=True).strip() if (cwd / ".git").exists() else "unknown"
    stalls = int(state.setdefault("stalls_by_niche", {}).get(niche, 0)) + 1
    state["stalls_by_niche"][niche] = stalls
    rec_status = "rolled_back"

state.setdefault("history", []).append({
    "action": action, "niche": niche, "hypothesis": hyp, "score": (last_eval or {}).get("score"), "failure_reason": fail
})
sf.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

svc = AscendRAGService()
exp = svc.record_experiment(
    operator=op,
    hypothesis=f"[{niche}] {hyp}",
    status=rec_status,
    failure_reason=fail or None,
    git_commit=head,
    soc="Ascend910B4",
    cann_version="9.2.1",
    technique=[niche],
    notes=f"action={action} score={(last_eval or {}).get('score')}",
)
stalls_now = int(state["stalls_by_niche"].get(niche, 0))
print(json.dumps({
    "ok": True,
    "action": action,
    "commit": head,
    "experiment_id": exp.get("experiment_id"),
    "champion_score": (state.get("champion") or {}).get("score"),
    "niche_stalls": stalls_now,
    "breakthrough_mode_triggered": stalls_now >= 3,
}, ensure_ascii=False, indent=2))
`;
      try {
        const res = execFileSync(RAG_PYTHON, ["-c", helperPy], { encoding: "utf-8", timeout: 45000 });
        refreshFooterStatus(ctx);
        return { content: [{ type: "text", text: res.trim() }], details: {} };
      } catch (err: any) {
        return {
          content: [{ type: "text", text: `ascend_git_verdict failed: ${String(err?.stderr || err?.message || err).slice(0, 800)}` }],
          details: {},
        };
      }
    },
  });

  // 7. Interactive Slash Commands for daily `wsl -> pi` workflow
  pi.registerCommand("sprint-status", {
    description: "Show Ascend 910B4 sprint champion, Top-5 score-gradient targets, stalls, and active model",
    handler: async (_args, ctx) => {
      refreshFooterStatus(ctx);
      const sf = path.join(ctx.cwd || process.cwd(), ".opt_sprint_state.json");
      if (!fs.existsSync(sf)) {
        ctx.ui?.notify?.(
          `Model: ${ctx.model?.provider}/${ctx.model?.id} (thinking=${ctx.thinkingLevel}) | No .opt_sprint_state.json yet — run /sprint-go or ascend_nb_eval(mode='compass').`,
          "info"
        );
        return;
      }
      const st = JSON.parse(fs.readFileSync(sf, "utf-8"));
      const top = ((st.headroom || {}).top_targets || []).slice(0, 5);
      const lines = [
        `Model: ${ctx.model?.id} (${ctx.thinkingLevel}) | Op: ${st.operator} | Champ: ${st.champion_commit} | Score: ${st.champion?.score} | Prom: ${st.promotions}`,
        `Recoverable: ${st.headroom?.total_recoverable_pts} pts | Stalls: ${JSON.stringify(st.stalls_by_niche || {})}`,
        ...top.map(
          (t: any) =>
            `  case ${t.case_id} [${t.niche}]: ${t.time_us}us vs ${t.tbest_us}us (+${t.recoverable_total_pts}pts, ${t.pts_per_us_saved} pts/us)`
        ),
      ];
      ctx.ui?.notify?.(lines.join("\n"), "info");
    },
  });

  pi.registerCommand("sprint-failover", {
    description: "Rotate to the next healthy work2api model in the failover ring (keeping thinking=max)",
    handler: async (_args, ctx) => {
      const curId = ctx.model?.id || "";
      const curIdx = FAILOVER_RING.findIndex(([, mid]) => mid === curId);
      for (let step = 1; step <= FAILOVER_RING.length; step++) {
        const [prov, mid] = FAILOVER_RING[(curIdx + step + FAILOVER_RING.length) % FAILOVER_RING.length];
        const nextModel = ctx.modelRegistry?.find?.(prov, mid);
        if (nextModel && (await pi.setModel(nextModel))) {
          try {
            pi.setThinkingLevel("max");
          } catch {
            // ignore
          }
          refreshFooterStatus(ctx);
          ctx.ui?.notify?.(`Switched model -> ${prov}/${mid} (thinking=max)`, "info");
          return;
        }
      }
      ctx.ui?.notify?.("No alternate work2api model available in models.json.", "error");
    },
  });

  pi.registerCommand("sprint-go", {
    description: "Start autonomous 50-case Ascend 910B4 closed-loop optimization sprint in current repo",
    handler: async (args, ctx) => {
      const extra = args?.trim() ? `\nExtra user constraints: ${args.trim()}` : "";
      pi.sendUserMessage(
        "启动 Ascend 910B4 50 点极限冲刺闭环（严格遵循 ascend-50case-sprint 技能）：\n" +
          "1) 若尚无 .opt_sprint_state.json，先调用 `ascend_nb_eval(mode='compass')` 测基线并调用 `ascend_git_verdict(action='promote', ...)` 锁定基线冠军，再调用 `inspect_kernel_isa` 做 Phase 0 硅片解剖；\n" +
          "2) 每轮针对 `top_5_targets` 里边际得分梯度最高的 Niche，先查 `build_optimization_brief`（Tabu List）与 `lookup_cann_header`，必要时调 `solve_ub_schedule`，在 7 个白名单文件内只实施 1 个正交原子改动；\n" +
          "3) 先用 `ascend_nb_eval(mode='fast', only_cases=...)` 快筛，有收益再跑 `ascend_nb_eval(mode='compass')` 全量三通路帕累托验收；\n" +
          "4) 每轮必须调用 `ascend_git_verdict(action='promote'|'rollback', ...)` 完成 git 晋升/回滚与 RAG 写回；单 Niche 连续 3 轮无进展自动切入反先验突破模式。" +
          extra
      );
    },
  });
}
