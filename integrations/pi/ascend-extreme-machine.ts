/**
 * Pi 1.9.1 Native In-Process Extension: Ascend 910B4 Extreme Operator Optimization Machine (v5.0)
 *
 * Built for zero-friction daily workflow: `cd ~/confusiontransposeD && pi` -> "将confusiontransposeD优化到极限"
 *
 * v5.0 Two-Phase Physical-Optimality Architecture (6 Native Atomic Tools + 10 Direct MCP Tools = 16 Surgical Tools):
 * 1. Phase 0.5 Automated Floor-Peeling Engine (`ascend_floor_peel`):
 *    Automatically runs when >=40% of cases cluster near a shared floor above tbest — measures live T_empty
 *    (STARS + BiSheng ABI), tests global launch/ABI levers (KERNEL_TASK_TYPE_DEFAULT, no-tail MTE3_MTE2 sync),
 *    and writes a Hardware-Verified Floor Certificate into `.opt_sprint_state.json`.
 * 2. Phase 1 Root-Cause Clustered Batch Harvest (`ascend_nb_eval` + `ascend_nb_sweep` + `ascend_git_verdict`):
 *    Partitions non-saturated cases into 3 orthogonal physical clusters (multicore_backfire, scalar_micro_excess,
 *    hbm_large) and attacks an entire cluster (3-6 cases, +0.8~+3.5 pts/round) per compile cycle instead of noisy 1-case tweaks.
 * 3. Phase 2 2-Stall Dual-Model Parallel MAP-Elites (`ascend_nb_msprof` + `ascend_parallel_evolve`):
 *    Automatically captures live 8-CSV msprof counters and forks Official DeepSeek V4.1 Flash + MiniMax-M4 in parallel
 *    git worktrees whenever a cluster stalls >= 2 rounds.
 * 4. Hard Guardrails, SSH Tunnel Blink Resilience, Auto-Bootstrap on Fresh `nb` Containers, and 5-Model Auto-Failover.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { execFileSync, execSync, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

/**
 * Non-blocking child_process.spawn wrapper for ALL long-running hardware/SSH/RAG tools.
 * Eliminates Pi TUI freezes AND prevents Node event-loop starvation (which caused UND_ERR_SOCKET disconnects!).
 * Streams live progress via `onUpdate` and honors `signal` (Esc immediately kills child cleanly).
 */
function runAsyncCommand(
  bin: string,
  args: string[],
  opts: {
    cwd?: string;
    input?: string | Buffer;
    timeoutMs?: number;
    signal?: AbortSignal;
    onUpdate?: (update: any) => void;
    label?: string;
  } = {}
): Promise<{ stdout: string; stderr: string; code: number }> {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, {
      cwd: opts.cwd,
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    let settled = false;
    let lastEmit = 0;
    const t0 = Date.now();

    const emitStatus = (msg: string) => {
      if (!opts.onUpdate) return;
      const now = Date.now();
      if (now - lastEmit < 1500) return;
      lastEmit = now;
      const sec = Math.round((now - t0) / 1000);
      try {
        opts.onUpdate({
          content: [{ type: "text", text: `[${opts.label || bin} | ${sec}s] ${msg}` }],
          details: {},
        });
      } catch {
        // ignore UI update errors
      }
    };

    const heartbeat = opts.onUpdate
      ? setInterval(() => emitStatus("running on nb (event loop live — press Esc anytime to abort)..."), 8000)
      : null;

    const cleanup = () => {
      if (heartbeat) clearInterval(heartbeat);
      if (timer) clearTimeout(timer);
      if (opts.signal) opts.signal.removeEventListener("abort", onAbort);
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      try {
        child.kill("SIGTERM");
        setTimeout(() => {
          try {
            child.kill("SIGKILL");
          } catch {
            // ignore
          }
        }, 1500);
      } catch {
        // ignore
      }
      reject(new Error(`Aborted by user (${opts.label || bin})`));
    };

    if (opts.signal) {
      if (opts.signal.aborted) {
        onAbort();
        return;
      }
      opts.signal.addEventListener("abort", onAbort, { once: true });
    }

    const timer = opts.timeoutMs
      ? setTimeout(() => {
          if (settled) return;
          settled = true;
          cleanup();
          try {
            child.kill("SIGTERM");
            setTimeout(() => {
              try {
                child.kill("SIGKILL");
              } catch {
                // ignore
              }
            }, 1500);
          } catch {
            // ignore
          }
          reject(new Error(`Timed out after ${Math.round(opts.timeoutMs! / 1000)}s (${opts.label || bin})`));
        }, opts.timeoutMs)
      : null;

    child.stdout.on("data", (chunk: Buffer) => {
      const s = chunk.toString("utf-8");
      stdout += s;
      const lastLine = s.trim().split("\n").pop();
      if (lastLine && !lastLine.startsWith("{") && lastLine.length < 160) emitStatus(lastLine);
    });
    child.stderr.on("data", (chunk: Buffer) => {
      const s = chunk.toString("utf-8");
      stderr += s;
      const lastLine = s.trim().split("\n").pop();
      if (lastLine && lastLine.length < 160) emitStatus(lastLine);
    });
    child.on("error", (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });
    child.on("close", (code) => {
      if (settled) return;
      settled = true;
      cleanup();
      const rc = code ?? 0;
      if (rc !== 0 && !stdout.trim()) {
        reject(new Error(`${opts.label || bin} exited with code ${rc}: ${stderr.slice(-500)}`));
      } else {
        resolve({ stdout, stderr, code: rc });
      }
    });

    if (opts.input !== undefined) {
      child.stdin.write(opts.input);
    }
    child.stdin.end();
  });
}

const RAG_ROOT = process.env.ASCEND_RAG_ROOT || "/home/jack/ascend-operator-rag";
const RAG_PYTHON = path.join(RAG_ROOT, ".venv/bin/python");
const CALIB_JSON = path.join(RAG_ROOT, "corpus/hardware_baselines/ascend910b4-empirical-calibration.json");
const LOCAL_EVAL_MIRROR = process.env.ASCEND_LOCAL_EVAL_DIR || "/home/jack/fiftyevaluation";
const DEFAULT_REMOTE_HOST = process.env.ASCEND_REMOTE_HOST || "nb";
const DEFAULT_REMOTE_EVAL_DIR = process.env.ASCEND_REMOTE_EVAL_DIR || "~/fiftyevaluation";
const MAX_AUTO_ROUNDS = Number(process.env.ASCEND_MAX_AUTO_ROUNDS || "20");

// Official DeepSeek V4.1 Flash first, followed by heterogeneous work2api pools
const FAILOVER_RING: Array<[string, string]> = [
  ["cc-switch-deep-seek", "deepseek-flash"],
  ["work2api", "workbuddy/minimax-m4"],
  ["work2api", "kimi-k3.1-pro"],
  ["work2api", "workbuddy/max-model"],
  ["work2api", "workbuddy/deepseek-v4.1-flash-sg"],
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
const WSL_ROOT_FIND_RE = /\bfind\s+\/\s+/;
const SRC_PATH_RE = /[^\s"';&|()<>]+\.(?:cpp|h|hpp)\b/gi;
const TRANSIENT_POOL_ERR_RE = /(503|429|quota_exhausted|account_unavailable|rate.?limit|overloaded|capacity|timeout)/i;
const EXTREME_INTENT_RE = /(优化到极限|压榨到极限|极限优化|极限性能|50\s*个?点|extreme.*opt|sprint|push.*limit|roofline)/i;
const READONLY_INTENT_RE = /(不要编辑|不要修改|只读|别改|先分析|问一下|只做.*确认|不要跑)/i;
const PREMATURE_CLOSURE_RE =
  /(closed analytically|provably closed|cluster is closed|no promotable change|irreducible floor|saturated at an irreducible|no change made|verification round|no code change)/i;

function isAscendOpRepo(cwd: string): boolean {
  return fs.existsSync(path.join(cwd, "op_kernel")) && fs.existsSync(path.join(cwd, "op_host"));
}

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
      const hr = st.headroom || {};
      const cert = hr.optimality_certificate || {};
      const clusters = (hr.cluster_action_plan || []).slice(0, 3);
      const clSummary = clusters
        .map(
          (c: any) =>
            `${c.cluster}(${c.case_count} cases: [${(c.case_ids || []).slice(0, 6).join(",")}], +${c.harvestable_pts_above_floor}pts above floor)`
        )
        .join("; ");
      const floorInfo = st.floor_certificate
        ? `verified T_empty=${st.floor_certificate.empty_task_us}us (aiv=${st.floor_certificate.empty_aiv_us}us, stars=${st.floor_certificate.empty_stars_us}us, lever=${st.floor_certificate.global_lever_found})`
        : "UNPEELLED (run ascend_floor_peel first if common_mode_floor_detected=true)";
      frontier =
        `\nActive Sprint Frontier: champion=${st.champion_commit || "?"} score=${st.champion?.estimated_total_score ?? st.champion?.score ?? "?"} ` +
        `(max_physical_ceil=${cert.max_physical_score_at_empty_floor ?? "?"}, harvestable_above_floor=${cert.harvestable_pts_above_empty_floor ?? "?"}pts) ` +
        `promotions=${st.promotions ?? 0} stalls=${JSON.stringify(st.stalls_by_niche || {})}.\n` +
        `Floor Certificate: ${floorInfo}.\n` +
        `Priority Physical Clusters: ${clSummary || "none"}.`;
    }
  } catch {
    // ignore
  }

  return (
    note +
    "\nCANN 9.2.1 Micro Floor Truth: Empty `return;` = 0.987-1.010us (STARS 0.526us + BiSheng ABI 0.461us, 1936B constant X29/X30 frame). " +
    "Never strip REGISTER_TILING_DEFAULT (breaks GetWorkspaceSize); never use scalar GM + DCCI (slower +140-340ns); " +
    "drop trailing MTE3_MTE2 sync in single-shot micro kernels (-40-80ns); collapse blk=2..8 on <=64KB to blk=1 (-0.4~0.6us STARS tax)." +
    frontier +
    "\nMachine Mandate: Use 6 native atomic tools (`ascend_floor_peel`, `ascend_nb_eval`, `ascend_git_verdict`, `ascend_nb_sweep`, `ascend_nb_msprof`, `ascend_parallel_evolve`) + 10 direct MCP tools " +
    "(`rank_compass_headroom`, `build_optimization_brief`, `inspect_kernel_isa`, `solve_ub_schedule`, `lookup_cann_header`, `audit_ascendc_kernel`)."
  );
}

const AUTONOMOUS_SPRINT_PROTOCOL = [
  "[AUTONOMOUS EXTREME SPRINT PROTOCOL v5.0 — FLOOR-PEELING + CLUSTER-HARVEST MODE ACTIVATED]",
  "You are running in Self-Driving Extreme Operator Optimization Mode inside a 7-file AscendC repository on Ascend 910B4 (`ssh nb` + `fiftyevaluation`).",
  "Execute this EXACT two-phase closed loop WITHOUT asking permission between rounds:",
  "1. PHASE 0 (Baseline + Real `elf64-hiipu` ISA X-Ray):",
  '   - If `.opt_sprint_state.json` does not exist yet: call `ascend_nb_eval(mode="compass")` (auto-bootstraps `nb:~/fiftyevaluation` if missing!) and immediately call `ascend_git_verdict(action="promote", niche="baseline", hypothesis="anchor baseline")` to lock the baseline champion.',
  '   - Call `inspect_kernel_isa(target_path="nb:~/fiftyevaluation/code/build/op_kernel/ascendc_kernels/binary/ascend910b")` (uses real `llvm-objdump -d`, NOT `msobjdump`) to inspect `.text` size, 16KiB ICache %, `user_stack_bytes` (minus 1936B ABI), and spills per `schMode`.',
  "2. PHASE 0.5 (MANDATORY Silicon Floor-Peeling — DO THIS BEFORE SINGLE-CASE TUNING!):",
  '   - If `common_mode_floor_detected: true` AND `floor_certificate` is not yet recorded in `.opt_sprint_state.json`: IMMEDIATELY call `ascend_floor_peel()`!',
  "   - If `ascend_floor_peel` discovers a global floor lever (`global_lever_found: true`, saving >=0.05us across all micro cases), apply that global lever FIRST (harvests +5~+15 pts in one round!).",
  "   - Otherwise lock the proven `T_empty` floor so you NEVER waste rounds chasing phantom ns on cases already within 0.15us of `T_empty`.",
  "3. PHASE 1 (3-Axis True-Platform Clustered Batch Harvest — Chase 100 pts on REAL Platform, NOT just Warm Pass A!):",
  "   - CRITICAL REAL-PLATFORM INSIGHT: The official platform runs 5 iterations (Cold ICache + Cold L2), NOT 40 warmups! Fixed +2.58us local offset hides Cold-ICache wins (`+0.63~1.46us` penalty on R14) and Cold-L2 HBM wins (`c31/32/33` are only 34%-52% of 1,088 GB/s!).",
  "   - Pick the #1 cluster from `cluster_action_plan` across ALL 3 real-platform axes:",
  "     * Axis B `cluster_cold_icache_wall` (BREAKS 84 -> 95-100 ON REAL PLATFORM!): shrink micro `.text < 1.5KiB`, cut 97KB x 11 fatbin / template bloat, eliminate `schMode_4` 13.2KiB / 743 spills, drive `mean_cold_delta_us` from `+0.74us -> <0.15us`!",
  "     * Axis A `cluster_multicore_backfire`: collapse ALL 2-64KB blk>1 cases (`blk=2..8`) to blk=1 vectorized UB path (+3.4 pts!).",
  "     * Axis A `cluster_scalar_micro_excess`: batch-vectorize 4-6 scalar-loop micro cases per round (`VNCHWCONV` / `Gather` / `GatherMask` + drop trailing `MTE3_MTE2` sync) (+6.3 pts!).",
  "     * Axis C `cluster_hbm_large`: push Cold-L2 HBM on `c31/c32/c33` from `34-52% -> >=80%` of 1,088 GB/s via 40-AIV balance + 512B Bank `+256B` + zero-spill ROT.",
  "   - Always check `build_optimization_brief` Tabu List FIRST, verify AscendC APIs via `lookup_cann_header`, solve UB/512B bank layouts via `solve_ub_schedule`.",
  "4. 4-STAGE FUNNEL & 3-AXIS PARETO VERDICT:",
  '   - Screen fast on the cluster: `ascend_nb_eval(mode="fast", only_cases="<cluster_only_cases_arg>")`.',
  '   - Gate full: `ascend_nb_eval(mode="compass", run_multiseed=(promotions % 5 == 4))`.',
  '   - Call `ascend_git_verdict(action="promote"|"rollback", niche="<cluster_name>", hypothesis=..., failure_reason=...)` on EVERY tested round!',
  "   - 3-Axis `PROMOTE_READY`: `50/50 Pass`, NO axis regresses (`A >= -0.05`, `B <= +0.08us`, `C <= -1.5%`), AND AT LEAST ONE axis achieves a real breakthrough (`A >= +0.05` OR `B mean_cold_gain >= +0.05us` OR `C mean_hbm_gain >= +2.5%`)!",
  "5. PHASE 2 (2-Stall Dual-Model Breakthrough) & PHASE 3 (Physical Optimality Certificate):",
  "   - After `>= 2` stalls on a cluster, STOP constant tweaks: call `ascend_nb_msprof(case_id=<worst_in_cluster>)` + `ascend_parallel_evolve(niche=..., target_cases=...)` to fork Official DeepSeek V4.1 Flash + MiniMax-M4 in parallel git worktrees and splice the winning redesign!",
  "   - When `optimality_certificate.physically_saturated: true` (all clusters harvested to physical floor), STOP and output the exact Physical Optimality Certificate (`Actual Score` vs `Max Physical Score at T_empty` vs `Unbreakable Floor Gap`).",
].join("\n");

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
    if (/\.(cpp|h|hpp)$/i.test(abs) && fs.existsSync(abs) && fs.statSync(abs).isFile()) candidates.add(abs);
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
    `\n... [Pi Ascend-Machine Entropy Pruner: compressed ${text.length} chars / ${lines.length} lines to preserve KV attention] ...`,
    ...(highlights.length > 0 ? ["--- Key Signals (Errors / Scores / Compass / ISA) ---", ...highlights] : []),
    "--- Tail ---",
    ...tail,
  ].join("\n");

  return pruned.length < text.length ? pruned : null;
}

function refreshFooterStatus(ctx: any, autoRounds = 0, sprintActive = false) {
  try {
    const cwd = ctx.cwd || process.cwd();
    const mId = ctx.model ? `${ctx.model.id}` : "no-model";
    const th = ctx.thinkingLevel || "max";
    let sprintPart = sprintActive ? `sprint r=${autoRounds}/${MAX_AUTO_ROUNDS}` : "ready";
    const sf = path.join(cwd, ".opt_sprint_state.json");
    if (fs.existsSync(sf)) {
      const st = JSON.parse(fs.readFileSync(sf, "utf-8"));
      const hr = st.headroom || {};
      const cert = hr.optimality_certificate || {};
      const cl0 = (hr.cluster_action_plan || [])[0];
      const tri = cert.three_axis_scorecard || {};
      const scVal = st.champion?.estimated_total_score ?? st.champion?.score ?? "?";
      const bVal = tri.axis_b_mean_cold_delta_us != null ? ` B=+${Number(tri.axis_b_mean_cold_delta_us).toFixed(2)}us` : "";
      const cVal = tri.axis_c_mean_cold_l2_roofline_pct != null ? ` C=${Math.round(Number(tri.axis_c_mean_cold_l2_roofline_pct))}%` : "";
      const clTag = cl0 ? ` cl=${String(cl0.cluster).replace("cluster_", "")}` : "";
      sprintPart =
        `A=${scVal}${bVal}${cVal} p=${st.promotions ?? 0}` +
        (sprintActive ? ` r=${autoRounds}/${MAX_AUTO_ROUNDS}` : "") +
        clTag;
    }
    ctx.ui?.setStatus?.("ascend-machine", `910B4 v7.0 | ${mId}:${th} | ${sprintPart}`);
  } catch {
    // ignore in non-TUI mode
  }
}

export default function ascendExtremeMachine(pi: ExtensionAPI) {
  let autoRoundsThisPrompt = 0;
  let sprintActiveThisPrompt = false;
  let failoversThisRun = 0;
  let lastRunErrorMsg = "";
  let lastAssistantText = "";
  let hadRealMutationSinceLastVerdict = false;
  let heterogeneousSwitchDone = false;

  pi.on("session_start", async (_event, ctx) => refreshFooterStatus(ctx));
  pi.on("model_select", async (_event, ctx) => refreshFooterStatus(ctx, autoRoundsThisPrompt, sprintActiveThisPrompt));
  pi.on("thinking_level_select", async (_event, ctx) => refreshFooterStatus(ctx, autoRoundsThisPrompt, sprintActiveThisPrompt));

  pi.on("agent_end", async (event) => {
    lastRunErrorMsg = "";
    lastAssistantText = "";
    const msgs: any[] = Array.isArray((event as any).messages) ? (event as any).messages : [];
    const lastA = [...msgs].reverse().find((m) => m?.role === "assistant");
    if (lastA?.errorMessage) {
      lastRunErrorMsg = String(lastA.errorMessage);
    }
    if (Array.isArray(lastA?.content)) {
      lastAssistantText = lastA.content
        .filter((p: any) => p?.type === "text" && typeof p.text === "string")
        .map((p: any) => p.text)
        .join("\n")
        .slice(-2000);
    }
  });

  // 1. KV-cache-preserving silicon truth + natural-language Auto-Sprint ignition
  pi.on("before_agent_start", async (event, ctx) => {
    const cwd = event.systemPromptOptions?.cwd || ctx.cwd || process.cwd();
    if (event.messageType === "user") {
      autoRoundsThisPrompt = 0;
      failoversThisRun = 0;
      lastRunErrorMsg = "";
      lastAssistantText = "";
      hadRealMutationSinceLastVerdict = false;
      heterogeneousSwitchDone = false;
      const promptText = String((event as any).prompt || "");
      sprintActiveThisPrompt =
        EXTREME_INTENT_RE.test(promptText) &&
        !READONLY_INTENT_RE.test(promptText) &&
        (isAscendOpRepo(cwd) || fs.existsSync(path.join(cwd, ".opt_sprint_state.json")));
    }

    if (event.systemPromptOptions?.sections) {
      event.systemPromptOptions.sections["ascend_910b4_silicon_machine"] = loadSiliconAnchor(cwd);
      if (sprintActiveThisPrompt || fs.existsSync(path.join(cwd, ".opt_sprint_state.json"))) {
        event.systemPromptOptions.sections["ascend_autonomous_sprint_protocol"] = AUTONOMOUS_SPRINT_PROTOCOL;
      }
    }
    refreshFooterStatus(ctx, autoRoundsThisPrompt, sprintActiveThisPrompt);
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
        hadRealMutationSinceLastVerdict = true;
      }
      return;
    }

    if (isToolCallEventType("bash", event)) {
      const cmd = String(event.input.command || "");
      if (WSL_ROOT_FIND_RE.test(cmd)) {
        return {
          block: true,
          reason:
            "WSL ROOT-FIND GUARD: `find / ...` crawls Windows `/mnt/c` and hangs for 10+ minutes. " +
            "Use `lookup_cann_header` (Tier-5 CANN 9.2.1 headers) or `ssh nb \"find /usr/local/Ascend ...\"` instead.",
        };
      }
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

  // 3. Surgical Bash log compression BEFORE entering KV context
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

  // 4. Automatic 503/quota failover + Multi-Round Self-Driving Sprint Heartbeat (up to MAX_AUTO_ROUNDS)
  pi.on("agent_before_settle", async (event, ctx) => {
    const entries: any[] = Array.isArray(event.entries) ? event.entries : [];

    // 4a. Automatic failover on 503 / quota_exhausted / rate_limit
    if (lastRunErrorMsg && TRANSIENT_POOL_ERR_RE.test(lastRunErrorMsg) && failoversThisRun < FAILOVER_RING.length - 1) {
      const curId = ctx.model?.id || "";
      const curProv = ctx.model?.provider || "";
      lastRunErrorMsg = "";
      const curIdx = FAILOVER_RING.findIndex(([p, mid]) => p === curProv && mid === curId);
      for (let step = 1; step < FAILOVER_RING.length; step++) {
        const [prov, mid] = FAILOVER_RING[(curIdx + step + FAILOVER_RING.length) % FAILOVER_RING.length];
        const nextModel = ctx.modelRegistry?.find?.(prov, mid);
        if (nextModel && (await pi.setModel(nextModel))) {
          try {
            pi.setThinkingLevel("max");
          } catch {
            // ignore
          }
          failoversThisRun += 1;
          ctx.ui?.notify?.(`[Auto-Failover] ${curProv}/${curId} errored -> switched to ${prov}/${mid} (thinking=max)`, "warning");
          refreshFooterStatus(ctx, autoRoundsThisPrompt, sprintActiveThisPrompt);
          return {
            entries: [
              ...entries,
              {
                type: "custom_message",
                customType: "ascend-auto-failover",
                content: `[Auto-Failover] Switched seamlessly to ${prov}/${mid} (thinking=max). Resume the exact step you were executing.`,
                display: true,
              },
            ],
            continue: true,
          };
        }
      }
    }

    // 4b. Multi-Round Autonomous Sprint Heartbeat (ONLY when this user turn activated sprint mode — never hijack read-only prompts!)
    const cwd = ctx.cwd || process.cwd();
    const stateFile = path.join(cwd, ".opt_sprint_state.json");
    const hasState = fs.existsSync(stateFile);
    if (!sprintActiveThisPrompt) return;
    if (autoRoundsThisPrompt >= MAX_AUTO_ROUNDS) {
      ctx.ui?.notify?.(`[Sprint Complete] Reached MAX_AUTO_ROUNDS=${MAX_AUTO_ROUNDS}. Run /sprint-go to continue another batch.`, "info");
      return;
    }

    const dirty = getModifiedGitFiles(cwd);
    if (dirty.length > 0) {
      autoRoundsThisPrompt += 1;
      refreshFooterStatus(ctx, autoRoundsThisPrompt, true);
      return {
        entries: [
          ...entries,
          {
            type: "custom_message",
            customType: "ascend-sprint-heartbeat",
            content:
              `[AUTONOMOUS HEARTBEAT ${autoRoundsThisPrompt}/${MAX_AUTO_ROUNDS}] Uncommitted edits exist (${dirty.slice(0, 5).join(", ")}). ` +
              "Do NOT stop yet: run `ascend_nb_eval` and then `ascend_git_verdict(action='promote'|'rollback', ...)` to record this round cleanly.",
            display: true,
          },
        ],
        continue: true,
      };
    }

    if (!hasState && sprintActiveThisPrompt) {
      autoRoundsThisPrompt += 1;
      refreshFooterStatus(ctx, autoRoundsThisPrompt, true);
      return {
        entries: [
          ...entries,
          {
            type: "custom_message",
            customType: "ascend-sprint-heartbeat",
            content:
              `[AUTONOMOUS HEARTBEAT ${autoRoundsThisPrompt}/${MAX_AUTO_ROUNDS}] Baseline not anchored yet. ` +
              "Call `ascend_nb_eval(mode='compass')` followed by `ascend_git_verdict(action='promote', niche='baseline', hypothesis='anchor baseline')`.",
            display: true,
          },
        ],
        continue: true,
      };
    }

    try {
      const state = JSON.parse(fs.readFileSync(stateFile, "utf-8"));
      const hr = state.headroom || {};
      const cert = hr.optimality_certificate || {};
      const clusters: any[] = hr.cluster_action_plan || [];
      const stalls = state.stalls_by_niche || {};
      const curScore = state.champion?.estimated_total_score ?? state.champion?.score ?? "?";

      // Phase 0.5 MANDATORY Floor-Peeling trigger BEFORE single-case/cluster edits!
      if (hr.common_mode_floor_detected && !state.floor_certificate) {
        autoRoundsThisPrompt += 1;
        refreshFooterStatus(ctx, autoRoundsThisPrompt, true);
        return {
          entries: [
            ...entries,
            {
              type: "custom_message",
              customType: "ascend-sprint-heartbeat",
              content:
                `[AUTONOMOUS HEARTBEAT ${autoRoundsThisPrompt}/${MAX_AUTO_ROUNDS} | PHASE 0.5 FLOOR-PEELING] ` +
                `Common-mode floor detected (score=${curScore}, est_max_at_empty_floor=${cert.max_physical_score_at_empty_floor ?? "?"}, unbreakable_floor_gap=${cert.unbreakable_floor_gap_pts_below_100 ?? "?"}pts). ` +
                "Call `ascend_floor_peel()` RIGHT NOW to prove live T_empty and test global ABI/launch levers (KERNEL_TASK_TYPE_DEFAULT, no-tail MTE3_MTE2 sync) before touching individual clusters!",
              display: true,
            },
          ],
          continue: true,
        };
      }

      // Phase 3 Physical Optimality Certificate check
      if (cert.physically_saturated) {
        ctx.ui?.notify?.(
          `[Physical Optimality Reached] score=${curScore} vs max_physical_ceil=${cert.max_physical_score_at_empty_floor} (excess=${cert.total_real_excess_micro_us}us).`,
          "info"
        );
        return;
      }

      // Phase 1 Root-Cause Clustered Batch Harvest (pick highest-harvestable cluster with stalls < 5)
      const nextCluster = clusters.find((c) => Number(stalls[c.cluster] || 0) < 5 && Number(c.harvestable_pts_above_floor || 0) >= 0.2);
      if (nextCluster) {
        const nStalls = Number(stalls[nextCluster.cluster] || 0);
        const prematureClosure =
          PREMATURE_CLOSURE_RE.test(lastAssistantText) && Number(nextCluster.harvestable_pts_above_floor || 0) >= 1.5;
        const isBreakthrough = nStalls >= 2 || prematureClosure;
        autoRoundsThisPrompt += 1;

        let switchNote = "";
        if (isBreakthrough && !heterogeneousSwitchDone && ctx.model?.provider === "cc-switch-deep-seek") {
          for (const [prov, mid] of FAILOVER_RING.slice(1, 3)) {
            const alt = ctx.modelRegistry?.find?.(prov, mid);
            if (alt && (await pi.setModel(alt))) {
              try {
                pi.setThinkingLevel("max");
              } catch {
                // ignore
              }
              heterogeneousSwitchDone = true;
              switchNote = ` [Heterogeneous Breakthrough Switch -> ${prov}/${mid} for fresh structural perspective!]`;
              break;
            }
          }
        }

        const batchIds = (nextCluster.case_ids || []).slice(0, 6).join(",");
        const closureSnippet = prematureClosure ? lastAssistantText.replace(/\s+/g, " ").slice(0, 260) : "";
        refreshFooterStatus(ctx, autoRoundsThisPrompt, true);
        return {
          entries: [
            ...entries,
            {
              type: "custom_message",
              customType: "ascend-sprint-heartbeat",
              content:
                `[AUTONOMOUS HEARTBEAT ${autoRoundsThisPrompt}/${MAX_AUTO_ROUNDS} | ${prematureClosure ? "ANTI-OVERCONFIDENCE ADVERSARIAL FALSIFICATION" : "CLUSTER HARVEST"}] ` +
                `Champion score=${curScore} (max_physical_ceil=${cert.max_physical_score_at_empty_floor ?? "?"}, harvestable_above_floor=${cert.harvestable_pts_above_empty_floor ?? "?"}pts). ` +
                `Active Cluster: \`${nextCluster.cluster}\` (${nextCluster.case_count} cases, +${nextCluster.harvestable_pts_above_floor}pts harvestable, excess=${nextCluster.total_excess_us}us, stalls=${nStalls}). ` +
                `Target batch cases: [${batchIds}].` +
                switchNote +
                `\nPlaybook: ${nextCluster.recommended_attack}\n` +
                (prematureClosure
                  ? `ALERT — OVERCONFIDENCE CLOSURE DETECTED ("${closureSnippet}")! NEVER trust a single context's analytical closure while +${nextCluster.harvestable_pts_above_floor}pts remain! ` +
                    `DO NOT run another no-op verification round — IMMEDIATELY call \`ascend_parallel_evolve(niche="${nextCluster.cluster}", target_cases="${batchIds}", incumbent_claim="${closureSnippet.replace(/"/g, "'")}")\` so 2 FRESH ZERO-HISTORY HETEROGENEOUS WORKERS (DeepSeek + MiniMax-M4, 15m budget) falsify your hidden assumption with working compiled code!`
                  : isBreakthrough
                    ? `MODE=BREAKTHROUGH (stalls=${nStalls} >= 2): STOP minor tweaks & NEVER run a zero-edit verification round! Run \`ascend_nb_msprof(case_id=${(nextCluster.case_ids || [0])[0]})\` + \`inspect_kernel_isa\`, then call \`ascend_parallel_evolve(niche="${nextCluster.cluster}", target_cases="${batchIds}")\` (900s async budget) to fork 2 fresh heterogeneous models in parallel worktrees!`
                    : `MODE=CLUSTERED BATCH HARVEST (ZERO NO-OP ROUNDS ALLOWED): Check \`build_optimization_brief\` Tabu List, apply ONE concrete structural patch fixing [${batchIds}] TOGETHER (or run 40x-fast host-only \`ascend_nb_sweep\`), screen via \`ascend_nb_eval(mode="fast", only_cases="${batchIds}", ab_verify=True)\`, gate via \`ascend_nb_eval(mode="compass")\`, and finalize via \`ascend_git_verdict(niche="${nextCluster.cluster}", ...)\`.`),
              display: true,
            },
          ],
          continue: true,
        };
      }
    } catch {
      // ignore malformed state
    }
  });

  // 5. Native Atomic Tool #1: `ascend_nb_eval` (Auto-bootstraps nb:~/fiftyevaluation + 4-stage funnel + Pareto check)
  pi.registerTool({
    name: "ascend_nb_eval",
    label: "Ascend 910B4 Eval Funnel",
    description:
      "Atomic 4-stage hardware evaluation funnel on Ascend 910B4 (nb): " +
      "auto-bootstraps `nb:~/fiftyevaluation` from local WSL mirror if missing (locking harness/data/runner read-only), " +
      "enforces 7-file whitelist + Tree-sitter AST audit, rsyncs 7 files to nb, runs check_submit.py + judge_npu.py " +
      "(fast --only OR full --opt-compass --calibrate-floor + optional multiseed), computes exact score gradients & Pareto verdict.",
    parameters: Type.Object({
      mode: Type.Union([Type.Literal("fast"), Type.Literal("fast_cold"), Type.Literal("fast_l2cold"), Type.Literal("compass")], {
        description: "'fast' (msprof warm on --only), 'fast_cold' (msprof cold-ICache on --only), 'fast_l2cold' (msprof 216MiB L2-flush on --only), 'compass' (full 50-case 3-axis Pass A/B/C + 12-case cold-ICache)",
      }),
      only_cases: Type.Optional(Type.String({ description: "Comma-separated case IDs for fast mode (e.g. '31,32,33')" })),
      remote_eval_dir: Type.Optional(Type.String({ description: "Remote fiftyevaluation path on nb (default: ~/fiftyevaluation)" })),
      remote_host: Type.Optional(Type.String({ description: "SSH host alias (default: nb)" })),
      skip_build: Type.Optional(Type.Boolean({ description: "Skip --build if binary is already compiled" })),
      run_multiseed: Type.Optional(Type.Boolean({ description: "Also run 50x4 multiseed correctness gate" })),
      ab_verify: Type.Optional(Type.Boolean({ description: "When true in fast/fast_cold/fast_l2cold mode, run back-to-back same-session A/B against clean HEAD champion to eliminate +-0.25us thermal drift!" })),
    }),
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const cwd = ctx.cwd || process.cwd();
      const host = params.remote_host || DEFAULT_REMOTE_HOST;
      const rdir = params.remote_eval_dir || DEFAULT_REMOTE_EVAL_DIR;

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

      const helperPy = `
import json, os, shlex, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(path.join(RAG_ROOT, "src"))})
from ascend_rag.silicon_engines import rank_compass_headroom

cwd = Path(${JSON.stringify(cwd)})
host = ${JSON.stringify(host)}
rdir = ${JSON.stringify(rdir)}
local_eval = Path(${JSON.stringify(LOCAL_EVAL_MIRROR)})
mode = ${JSON.stringify(params.mode)}
only_cases = ${JSON.stringify(params.only_cases || "")}
skip_build = ${params.skip_build ? "True" : "False"}
run_ms = ${params.run_multiseed ? "True" : "False"}
ab_verify = ${params.ab_verify ? "True" : "False"}
wl = ${JSON.stringify(WHITELIST_7_SUFFIXES)}

# Auto-bootstrap nb:~/fiftyevaluation via tar-over-ssh (works even on fresh containers without rsync!)
chk = subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"test -f {rdir}/harness/judge_npu.py"], capture_output=True, timeout=20)
bootstrapped = False
if chk.returncode != 0:
    if not local_eval.is_dir():
        print(json.dumps({"verdict": "ERROR_NO_EVAL_HARNESS", "reason": f"Missing {rdir} on {host} and local {local_eval}"}))
        sys.exit(0)
    tar_cmd = f"tar -czf - --exclude=.git --exclude=reports --exclude=cases -C {shlex.quote(str(local_eval))} . | ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(f'mkdir -p {rdir} && tar -xzf - -C {rdir}')}"
    rs = subprocess.run(["bash", "-lc", tar_cmd], text=True, capture_output=True, timeout=180)
    if rs.returncode != 0:
        print(json.dumps({"verdict": "ERROR_BOOTSTRAP_TRANSFER", "stderr": rs.stderr[-500:]}))
        sys.exit(0)
    bs = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"export PATH=/opt/venv/bin:/usr/local/bin:$PATH && bash {rdir}/bootstrap_nb.sh && chmod -R a-w {rdir}/harness {rdir}/data && chmod a-w {rdir}/runner/CMakeLists.txt {rdir}/runner/npu_runner.cpp"],
        text=True, capture_output=True, timeout=240
    )
    if bs.returncode != 0:
        print(json.dumps({"verdict": "ERROR_BOOTSTRAP_SCRIPT", "stdout": bs.stdout[-800:], "stderr": bs.stderr[-600:]}))
        sys.exit(0)
    bootstrapped = True

present_wl = [rel for rel in wl if (cwd / rel).is_file()]
if present_wl:
    tar_files = " ".join(shlex.quote(f) for f in present_wl)
    sync_cmd = f"tar -czf - -C {shlex.quote(str(cwd))} {tar_files} | ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(f'mkdir -p {rdir}/code && tar -xzf - -C {rdir}/code')}"
    r = subprocess.run(["bash", "-lc", sync_cmd], text=True, capture_output=True, timeout=45)
    if r.returncode != 0:
        print(json.dumps({"verdict": "ERROR_SYNC_7FILES", "stderr": r.stderr[-400:]}))
        sys.exit(0)

out_json = f"/tmp/pi_eval_{int(time.time())}.json"
flags = ["--out-json", out_json]
if not skip_build:
    flags.append("--build")
if mode == "compass":
    flags.extend(["--opt-compass", "--calibrate-floor", "--cold-cases", "0,1,2,3,4,6,11,16,29,30,33,49"])
elif mode == "fast_cold":
    flags.extend(["--msprof", "--profile-mode", "cold", "--rounds", "2"])
elif mode == "fast_l2cold":
    flags.extend(["--msprof", "--profile-mode", "l2cold", "--rounds", "2"])
else:
    flags.extend(["--msprof", "--profile-mode", "warm", "--rounds", "2"])
if only_cases:
    flags.extend(["--only", only_cases])

ms_cmd = "python3 harness/check_submit.py"
if run_ms:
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
ssh_opts = ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
def run_ssh_script(script_text, timeout_s=600):
    for attempt in range(2):
        proc = subprocess.run(["ssh", *ssh_opts, host, "bash -s"], input=script_text, text=True, capture_output=True, timeout=timeout_s)
        if proc.returncode != 255 or attempt == 1:
            return proc
        time.sleep(3)
    return proc

p = run_ssh_script(script, timeout_s=600)
if "===JSON_BEGIN===" not in p.stdout:
    print(json.dumps({"verdict": "ERROR_REMOTE_EVAL", "rc": p.returncode, "stdout_tail": p.stdout[-1200:], "stderr_tail": p.stderr[-800:]}, ensure_ascii=False))
    sys.exit(0)

raw = p.stdout.split("===JSON_BEGIN===", 1)[1].split("===JSON_END===", 1)[0].strip()
data = json.loads(raw)
(cwd / ".opt_last_eval.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
sf = cwd / ".opt_sprint_state.json"
floor_us = 0.99
if sf.is_file():
    try:
        _st0 = json.loads(sf.read_text(encoding="utf-8"))
        floor_us = float((_st0.get("floor_certificate") or {}).get("empty_task_us") or 0.99)
    except Exception:
        floor_us = 0.99
hr = rank_compass_headroom(raw, empty_floor_us=floor_us)

verdict = "EVAL_OK"
pareto_note = "no baseline champion yet (call ascend_git_verdict promote to set baseline)"
if sf.is_file() and mode == "compass":
    st = json.loads(sf.read_text(encoding="utf-8"))
    champ = st.get("champion") or {}
    if data.get("status") != "Pass":
        verdict = "REJECT_FAIL"
        pareto_note = f"status={data.get('status')}"
    elif champ.get("score") is not None:
        c_sc = float(data.get("estimated_total_score") if data.get("estimated_total_score") is not None else data.get("score", 0))
        b_sc = float(champ.get("estimated_total_score") if champ.get("estimated_total_score") is not None else champ.get("score", 0))
        gain = c_sc - b_sc
        c_cold = (data.get("opt_compass") or {}).get("cold_icache_probe") or {}
        b_cold = (champ.get("opt_compass") or {}).get("cold_icache_probe") or {}
        cold_diffs = [float(c_cold[k].get("cold_icache_us", 0)) - float(b_cold[k].get("cold_icache_us", 0)) for k in c_cold if k in b_cold]
        worst_b = max(cold_diffs, default=0.0)
        mean_b_gain = (-sum(cold_diffs) / len(cold_diffs)) if cold_diffs else 0.0
        c_hbm = (data.get("opt_compass") or {}).get("cold_l2_hbm_probe") or {}
        b_hbm = (champ.get("opt_compass") or {}).get("cold_l2_hbm_probe") or {}
        hbm_drops = [float(b_hbm[k].get("roofline_pct", 0)) - float(c_hbm[k].get("roofline_pct", 0)) for k in c_hbm if k in b_hbm]
        worst_c = max(hbm_drops, default=0.0)
        large_hbm_gains = [float(c_hbm[k].get("roofline_pct", 0)) - float(b_hbm[k].get("roofline_pct", 0)) for k in c_hbm if k in b_hbm and float(c_hbm[k].get("bytes", 0)) >= 1048576]
        mean_c_gain = (sum(large_hbm_gains) / len(large_hbm_gains)) if large_hbm_gains else 0.0

        axis_a_win = (gain >= 0.05 and worst_b <= 0.08 and worst_c <= 1.5)
        axis_b_win = (mean_b_gain >= 0.05 and gain >= -0.05 and worst_b <= 0.08 and worst_c <= 1.5)
        axis_c_win = (mean_c_gain >= 2.5 and gain >= -0.05 and worst_b <= 0.08 and worst_c <= 1.5)
        if axis_a_win or axis_b_win or axis_c_win:
            win_axes = [x for x, ok in (("A_warm", axis_a_win), ("B_cold_icache", axis_b_win), ("C_cold_l2_hbm", axis_c_win)) if ok]
            verdict = "PROMOTE_READY"
            pareto_note = f"WIN[{','.join(win_axes)}]: A={b_sc:.4f}->{c_sc:.4f} ({gain:+.4f}), B_mean_gain={mean_b_gain:+.3f}us (worst={worst_b:+.3f}us), C_large_gain={mean_c_gain:+.2f}% (worst_drop={worst_c:+.2f}%)"
        else:
            verdict = "REJECT_PARETO"
            pareto_note = f"No 3-axis win: A={gain:+.4f} (need>=+0.05), B_mean_gain={mean_b_gain:+.3f}us (>=+0.05), C_large_gain={mean_c_gain:+.2f}% (>=+2.5%), worst_b={worst_b:+.3f}us, worst_c_drop={worst_c:+.2f}%"

out = {
    "verdict": verdict,
    "bootstrapped_remote_eval": bootstrapped,
    "mode": mode,
    "status": data.get("status"),
    "pass_count": data.get("pass_count"),
    "score": data.get("score"),
    "estimated_total_score": data.get("estimated_total_score"),
    "pareto_note": pareto_note,
    "total_recoverable_pts": hr.get("total_recoverable_pts"),
    "common_mode_floor_detected": hr.get("common_mode_floor_detected"),
    "optimality_certificate": hr.get("optimality_certificate"),
    "cluster_action_plan": hr.get("cluster_action_plan"),
    "saturated_count": hr.get("saturated_cases_count"),
    "top_5_targets": (hr.get("top_targets") or [])[:5],
    "fast_per_case_us": (
        {str(r.get("case", i)): {"raw_us": r.get("raw_time_us", r.get("time")), "aiv_us": r.get("aiv_us"), "blk": r.get("block_num"), "icm": r.get("icache_miss_rate"), "st": r.get("testcase_status")}
         for i, r in enumerate(data.get("result") or [])}
        if mode != "compass" else None
    ),
    "opt_compass_warnings": hr.get("opt_compass_warnings"),
    "kernel_binary_bytes": data.get("kernel_binary_bytes"),
}

# Optional same-session back-to-back A/B against clean HEAD champion (eliminates +-0.25us thermal drift!)
if ab_verify and mode != "compass" and data.get("status") == "Pass":
    import tempfile as _tf
    cand_map = {str(r.get("case", i)): float(r.get("raw_time_us") if r.get("raw_time_us") is not None else (r.get("time") or 0))
                for i, r in enumerate(data.get("result") or [])}
    ab_dir = Path(_tf.mkdtemp(prefix="pi_ab_head_"))
    try:
        # Export clean HEAD whitelisted files to temp dir and sync to nb for immediate control run
        head_tar = subprocess.run(["git", "archive", "HEAD", *present_wl], cwd=str(cwd), capture_output=True, check=True)
        subprocess.run(["tar", "-xf", "-", "-C", str(ab_dir)], input=head_tar.stdout, check=True)
        tar_files = " ".join(shlex.quote(f) for f in present_wl)
        sync_head = f"tar -czf - -C {shlex.quote(str(ab_dir))} {tar_files} | ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(f'mkdir -p {rdir}/code && tar -xzf - -C {rdir}/code')}"
        subprocess.run(["bash", "-lc", sync_head], check=True, text=True, capture_output=True, timeout=45)
        p_ctrl = run_ssh_script(script, timeout_s=360)
        if "===JSON_BEGIN===" in p_ctrl.stdout:
            ctrl_data = json.loads(p_ctrl.stdout.split("===JSON_BEGIN===", 1)[1].split("===JSON_END===", 1)[0].strip())
            ctrl_map = {str(r.get("case", i)): float(r.get("raw_time_us") if r.get("raw_time_us") is not None else (r.get("time") or 0))
                        for i, r in enumerate(ctrl_data.get("result") or [])}
            ab_deltas = {k: round(cand_map[k] - ctrl_map[k], 4) for k in cand_map if k in ctrl_map}
            out["ab_back_to_back"] = {
                "candidate_sum_us": round(sum(cand_map.values()), 4),
                "champion_head_sum_us": round(sum(ctrl_map.values()), 4),
                "net_delta_us": round(sum(ab_deltas.values()), 4),
                "per_case_delta_us": ab_deltas,
                "verdict": "TRUE_WIN" if sum(ab_deltas.values()) <= -0.05 else ("NOISE_OR_NULL" if sum(ab_deltas.values()) < 0.05 else "TRUE_REGRESSION"),
            }
        # Restore candidate files on nb so remote matches working tree
        sync_back = f"tar -czf - -C {shlex.quote(str(cwd))} {tar_files} | ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(f'mkdir -p {rdir}/code && tar -xzf - -C {rdir}/code')}"
        subprocess.run(["bash", "-lc", sync_back], check=False, text=True, capture_output=True, timeout=45)
    except Exception as _ab_e:
        out["ab_back_to_back"] = {"error": str(_ab_e)[:200]}
    finally:
        import shutil as _sh
        _sh.rmtree(ab_dir, ignore_errors=True)

print(json.dumps(out, ensure_ascii=False, indent=2))
`;
      try {
        const { stdout } = await runAsyncCommand(RAG_PYTHON, ["-c", helperPy], {
          timeoutMs: 900000,
          signal,
          onUpdate,
          label: `ascend_nb_eval(${params.mode})`,
        });
        return { content: [{ type: "text", text: stdout.trim() }], details: {} };
      } catch (err: any) {
        return {
          content: [{ type: "text", text: `ascend_nb_eval failed: ${String(err?.stderr || err?.message || err).slice(0, 800)}` }],
          details: {},
        };
      }
    },
  });

  // 6. Native Atomic Tool #2: `ascend_git_verdict` (Atomic Promote / Rollback + Mandatory RAG Tabu Write-Back)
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
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const cwd = ctx.cwd || process.cwd();
      const opName = params.operator || "ConfusionTransposeD";
      const host = params.remote_host || DEFAULT_REMOTE_HOST;
      const rdir = params.remote_eval_dir || DEFAULT_REMOTE_EVAL_DIR;

      const dirtyNow = getModifiedGitFiles(cwd);
      const isNoopRollback =
        params.action === "rollback" &&
        dirtyNow.length === 0 &&
        !hadRealMutationSinceLastVerdict &&
        /(verif|audit|analy|no code change|no change|certif)/i.test(`${params.hypothesis} ${params.failure_reason || ""}`);
      if (isNoopRollback) {
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(
                {
                  ok: false,
                  noop_blocked: true,
                  reason:
                    "NO-OP VERIFICATION/ANALYSIS ROLLBACK BLOCKED: 0 files changed and 0 sweeps ran. " +
                    "Do NOT pollute RAG Tabu memory or burn sprint budget with empty verification rounds! " +
                    "Either write & test ONE concrete structural patch (e.g. Host-precomputed Gather table / 32-core balance / schMode_4 split) OR call `ascend_parallel_evolve` to bring 2 fresh adversarial workers!",
                },
                null,
                2
              ),
            },
          ],
          details: {},
        };
      }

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
had_real_mut = ${hadRealMutationSinceLastVerdict || dirtyNow.length > 0 ? "True" : "False"}

sf = cwd / ".opt_sprint_state.json"
state = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else {"operator": op, "promotions": 0, "stalls_by_niche": {}, "history": []}
prev_champ = state.get("champion") or {}
last_eval_path = cwd / ".opt_last_eval.json"
last_eval = json.loads(last_eval_path.read_text(encoding="utf-8")) if last_eval_path.is_file() else None

# Capture real git_diff BEFORE commit/rollback so RAG records exact code mutations
diff_txt = ""
try:
    diff_stat = subprocess.run(["git", "diff", "--stat"], cwd=str(cwd), text=True, capture_output=True, timeout=5).stdout.strip()
    diff_body = subprocess.run(["git", "diff", "--unified=1"], cwd=str(cwd), text=True, capture_output=True, timeout=5).stdout[:2400]
    diff_txt = (diff_stat + "\\n" + diff_body).strip()
except Exception:
    diff_txt = ""

# Extract per-shape baseline vs candidate deltas for RAG experiment_shapes table!
per_shape = []
if last_eval and prev_champ:
    prev_by_c = {r.get("case"): r for r in (prev_champ.get("result") or []) if r.get("case") is not None}
    for r in (last_eval.get("result") or []):
        cid = r.get("case")
        pr = prev_by_c.get(cid)
        if cid is not None and pr and r.get("raw_time_us") and pr.get("raw_time_us"):
            b_u = float(pr["raw_time_us"])
            c_u = float(r["raw_time_us"])
            if abs(c_u - b_u) >= 0.03:
                per_shape.append({
                    "case_name": f"c{cid}",
                    "dtype": str(r.get("dtype") or ""),
                    "baseline_us": round(b_u, 4),
                    "candidate_us": round(c_u, 4),
                    "correctness": "pass" if r.get("testcase_status") == "Pass" else "fail",
                })

if action == "promote":
    if not last_eval:
        print(json.dumps({"ok": False, "error": "No .opt_last_eval.json found. Run ascend_nb_eval(mode='compass') first."}))
        sys.exit(0)
    changed = [f for f in wl if (cwd / f).is_file()]
    subprocess.run(["git", "add"] + changed, cwd=str(cwd), check=False, capture_output=True)
    msg = f"opt({niche}): score={last_eval.get('score')} | {hyp[:72]}"
    subprocess.run(["git", "commit", "-m", msg], cwd=str(cwd), check=False, capture_output=True)
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(cwd), text=True).strip()
    state["operator"] = op
    state["champion_commit"] = head
    state["champion"] = last_eval
    _fl_us = float((state.get("floor_certificate") or {}).get("empty_task_us") or 1.007)
    state["headroom"] = rank_compass_headroom(json.dumps(last_eval), empty_floor_us=_fl_us)
    state["promotions"] = int(state.get("promotions", 0)) + 1
    state.setdefault("stalls_by_niche", {})[niche] = 0
    rec_status = "success"
else:
    subprocess.run(["git", "checkout", "--", "."], cwd=str(cwd), check=False)
    present_wl = [f for f in wl if (cwd / f).is_file()]
    if present_wl:
        import shlex as _shlex
        tar_files = " ".join(_shlex.quote(f) for f in present_wl)
        sync_cmd = f"tar -czf - -C {_shlex.quote(str(cwd))} {tar_files} | ssh -o BatchMode=yes {_shlex.quote(host)} {_shlex.quote(f'mkdir -p {rdir}/code && tar -xzf - -C {rdir}/code')}"
        subprocess.run(["bash", "-lc", sync_cmd], check=False, capture_output=True, timeout=45)
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(cwd), text=True).strip() if (cwd / ".git").exists() else "unknown"
    stalls = int(state.setdefault("stalls_by_niche", {}).get(niche, 0)) + 1
    state["stalls_by_niche"][niche] = stalls
    rec_status = "rolled_back"

state.setdefault("history", []).append({
    "action": action, "niche": niche, "hypothesis": hyp, "score": (last_eval or {}).get("score"), "failure_reason": fail
})
sf.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

exp_id = None
if action == "promote" or had_real_mut or diff_txt:
    svc = AscendRAGService()
    exp = svc.record_experiment(
        operator=op,
        hypothesis=f"[{niche}] {hyp}",
        modification=diff_txt[:1500],
        git_diff=diff_txt[:2400] or None,
        per_shape_results=per_shape[:25] or None,
        status=rec_status,
        failure_reason=fail or None,
        git_commit=head,
        soc="Ascend910B4",
        cann_version="9.2.1",
        technique=[niche],
        notes=f"action={action} score={(last_eval or {}).get('score')} shapes_changed={len(per_shape)}",
    )
    exp_id = exp.get("experiment_id")
stalls_now = int(state["stalls_by_niche"].get(niche, 0))
print(json.dumps({
    "ok": True,
    "action": action,
    "commit": head,
    "experiment_id": exp_id,
    "recorded_shapes": len(per_shape),
    "champion_score": (state.get("champion") or {}).get("score"),
    "niche_stalls": stalls_now,
    "breakthrough_mode_triggered": stalls_now >= 2,
}, ensure_ascii=False, indent=2))
`;
      try {
        const { stdout } = await runAsyncCommand(RAG_PYTHON, ["-c", helperPy], {
          timeoutMs: 90000,
          signal,
          onUpdate,
          label: `ascend_git_verdict(${params.action})`,
        });
        hadRealMutationSinceLastVerdict = false;
        if (params.action === "promote") {
          const primary = ctx.modelRegistry?.find?.(FAILOVER_RING[0][0], FAILOVER_RING[0][1]);
          if (primary && ctx.model?.id !== FAILOVER_RING[0][1]) {
            await pi.setModel(primary);
            try {
              pi.setThinkingLevel("max");
            } catch {
              // ignore
            }
          }
          heterogeneousSwitchDone = false;
        }
        refreshFooterStatus(ctx, autoRoundsThisPrompt, sprintActiveThisPrompt);
        return { content: [{ type: "text", text: stdout.trim() }], details: {} };
      } catch (err: any) {
        return {
          content: [{ type: "text", text: `ascend_git_verdict failed: ${String(err?.stderr || err?.message || err).slice(0, 800)}` }],
          details: {},
        };
      }
    },
  });

  // 7. Native Atomic Tool #3: `ascend_nb_sweep` (Remote Batch Constant/Tiling Sweeper on nb)
  pi.registerTool({
    name: "ascend_nb_sweep",
    label: "Ascend 910B4 Parameter Sweeper",
    description:
      "Batch-sweep discrete parameter/constant candidates in ONE whitelisted file on nb (testing only target `only_cases`) " +
      "without permanently mutating local git, returning a sorted empirical latency table.",
    parameters: Type.Object({
      target_file: Type.String({ description: "Relative path inside the 7-file whitelist (e.g. op_host/confusion_transpose_d_tiling.cpp)" }),
      only_cases: Type.String({ description: "Comma-separated target case IDs (e.g. '31,32,33')" }),
      profile_mode: Type.Optional(Type.Union([Type.Literal("warm"), Type.Literal("cold"), Type.Literal("l2cold")], { description: "Hardware msprof mode (default: warm)" })),
      variants: Type.Array(
        Type.Object({
          label: Type.String(),
          find: Type.String({ description: "Exact substring to replace in target_file" }),
          replace: Type.String({ description: "Replacement substring for this variant" }),
        }),
        { description: "Up to 8 candidate parameter mutations to sweep" }
      ),
      remote_eval_dir: Type.Optional(Type.String()),
      remote_host: Type.Optional(Type.String()),
    }),
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const cwd = ctx.cwd || process.cwd();
      const rel = params.target_file.replace(/\\/g, "/");
      if (!WHITELIST_7_SUFFIXES.some((sfx) => rel.endsWith(sfx))) {
        return {
          content: [{ type: "text", text: JSON.stringify({ error: `target_file '${rel}' is not in the 7-file whitelist.` }) }],
          details: {},
        };
      }
      const absTarget = path.resolve(cwd, rel);
      if (!fs.existsSync(absTarget)) {
        return { content: [{ type: "text", text: JSON.stringify({ error: `File not found: ${absTarget}` }) }], details: {} };
      }

      const host = params.remote_host || DEFAULT_REMOTE_HOST;
      const rdir = params.remote_eval_dir || DEFAULT_REMOTE_EVAL_DIR;
      const origContent = fs.readFileSync(absTarget, "utf-8");
      const results: any[] = [];
      const isHostOnly = rel.startsWith("op_host/");
      hadRealMutationSinceLastVerdict = true;

      // Async push single file via ssh (non-blocking!)
      const pushFile = async (localFile: string, remotePath: string) => {
        const remoteExpr = remotePath.startsWith("~/")
          ? `"$HOME/${remotePath.slice(2).replace(/"/g, '\\"')}"`
          : `'${remotePath.replace(/'/g, "'\\''")}'`;
        await runAsyncCommand("ssh", ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", host, `cat > ${remoteExpr}`], {
          input: fs.readFileSync(localFile),
          timeoutMs: 30000,
          signal,
          label: "ssh push",
        });
      };

      try {
        const list = params.variants.slice(0, 8);
        for (let vi = 0; vi < list.length; vi++) {
          const v = list[vi];
          if (!origContent.includes(v.find)) {
            results.push({ label: v.label, status: "SKIP_NOT_FOUND" });
            continue;
          }
          onUpdate?.({
            content: [{ type: "text", text: `[ascend_nb_sweep ${vi + 1}/${list.length}] testing '${v.label}' (${isHostOnly ? "fast incremental host-only" : "full kernel"} build)...` }],
            details: {},
          });
          const mutated = origContent.replace(v.find, v.replace);
          const tmpFile = path.join("/tmp", `pi_sweep_${Date.now()}_${path.basename(rel)}`);
          fs.writeFileSync(tmpFile, mutated, "utf-8");
          try {
            await pushFile(tmpFile, `${rdir.replace(/\/$/, "")}/code/${rel}`);
            const outJson = `/tmp/pi_sw_${Date.now()}.json`;
            const pMode = params.profile_mode || "warm";
            // 40x FASTER host-only incremental rebuild (~2-3s vs 95s!) when sweeping op_host/*.cpp!
            const buildStep = isHostOnly
              ? [
                  `INC_OK=0`,
                  `if [ -f code/build/Makefile ] && [ -f code/build/op_host/libcust_opmaster_rt2.0.so ]; then`,
                  `  if cmake --build code/build --target cust_opmaster_rt2.0 --parallel 8 >/tmp/pi_sw_inc.log 2>&1; then`,
                  `    for d in code/build/packages/vendors/*/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64 code/build/packages/vendors/*/op_impl/ai_core/tbe/op_tiling; do`,
                  `      [ -d "$d" ] && cp -f code/build/op_host/libcust_opmaster_rt2.0.so "$d/" 2>/dev/null || true`,
                  `    done`,
                  `    INC_OK=1`,
                  `  fi`,
                  `fi`,
                  `if [ "$INC_OK" = "1" ]; then`,
                  `  python3 harness/judge_npu.py --msprof --profile-mode ${pMode} --rounds 2 --only ${params.only_cases} --out-json ${outJson}`,
                  `else`,
                  `  python3 harness/judge_npu.py --build --msprof --profile-mode ${pMode} --rounds 2 --only ${params.only_cases} --out-json ${outJson}`,
                  `fi`,
                ].join("\n")
              : `python3 harness/judge_npu.py --build --msprof --profile-mode ${pMode} --rounds 2 --only ${params.only_cases} --out-json ${outJson}`;

            const script = `set -euo pipefail\nexport PATH="/opt/venv/bin:/usr/local/bin:$PATH"\ncd ${rdir}\nsource env.sh\n${buildStep}\necho ===J===\ncat ${outJson}\nrm -f ${outJson} /tmp/pi_sw_inc.log\n`;
            const { stdout: p } = await runAsyncCommand("ssh", ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", host, "bash -s"], {
              input: script,
              timeoutMs: 300000,
              signal,
              onUpdate,
              label: `sweep:${v.label}`,
            });
            const raw = p.split("===J===")[1]?.trim() || "{}";
            const d = JSON.parse(raw);
            const perCase: Record<string, number> = {};
            let sumUs = 0;
            let rIdx = 0;
            for (const r of d.result || d.result_list || []) {
              const tVal = r.raw_time_us ?? r.msprof_us ?? r.time;
              if (tVal != null) {
                const cidKey = r.case != null ? String(r.case) : (/^\d+$/.test(String(r.testcase_id ?? "")) ? String(r.testcase_id) : String(rIdx));
                perCase[cidKey] = Number(tVal);
                sumUs += Number(tVal);
              }
              rIdx += 1;
            }
            results.push({
              label: v.label,
              status: d.status,
              sum_us: Number(sumUs.toFixed(4)),
              per_case_us: perCase,
            });
          } catch (e: any) {
            results.push({ label: v.label, status: "ERROR", error: String(e?.message || e).slice(0, 200) });
          } finally {
            try {
              fs.unlinkSync(tmpFile);
            } catch {
              // ignore
            }
          }
        }
      } finally {
        try {
          await pushFile(absTarget, `${rdir.replace(/\/$/, "")}/code/${rel}`);
        } catch {
          // ignore
        }
      }

      results.sort((a, b) => (a.status === "Pass" ? 0 : 1) - (b.status === "Pass" ? 0 : 1) || (a.sum_us ?? 1e9) - (b.sum_us ?? 1e9));
      return { content: [{ type: "text", text: JSON.stringify({ target_file: rel, host_incremental: isHostOnly, only_cases: params.only_cases, ranked_variants: results }, null, 2) }], details: {} };
    },
  });

  // 7b. Native Atomic Tool #4: `ascend_nb_msprof` (Live CANN 9.2.1 8-CSV msprof op Pipe/Bank/L2/ICache Diagnosis)
  pi.registerTool({
    name: "ascend_nb_msprof",
    label: "Ascend 910B4 msprof 8-CSV Profiler",
    description:
      "Capture live CANN 9.2.1 `msprof op` 8-CSV hardware counters (PipeUtilization, ResourceConflictRatio, L2Cache, Memory, MemoryUB, OpBasicInfo) " +
      "for a single target case on `nb`, pull the CSVs back to WSL, and return exact Roofline + bottleneck diagnosis.",
    parameters: Type.Object({
      case_id: Type.Integer({ description: "Target case ID (0..49) to profile via msprof op on nb" }),
      operator: Type.Optional(Type.String({ description: "Operator name (default: ConfusionTransposeD)" })),
      remote_eval_dir: Type.Optional(Type.String()),
      remote_host: Type.Optional(Type.String()),
    }),
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const host = params.remote_host || DEFAULT_REMOTE_HOST;
      const rdir = params.remote_eval_dir || DEFAULT_REMOTE_EVAL_DIR;
      const opName = params.operator || "ConfusionTransposeD";
      const cid = Number(params.case_id);

      const helperPy = `
import json, shlex, shutil, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(path.join(RAG_ROOT, "src"))})
from ascend_rag.service import AscendRAGService

host = ${JSON.stringify(host)}
rdir = ${JSON.stringify(rdir)}
op = ${JSON.stringify(opName)}
cid = ${cid}
tag = f"pi_msprof_c{cid}_{int(time.time())}"
rprof = f"/tmp/{tag}"
ltmp = Path(tempfile.mkdtemp(prefix=f"{tag}_"))
try:
    script = f"""
set -euo pipefail
export PATH="/opt/venv/bin:/usr/local/bin:$PATH"
cd {rdir}
source env.sh
rm -rf {rprof}
msprof op --output={rprof} python3 harness/judge_npu.py --only {cid} --warmup 2 --iters 3 --rounds 1 >/tmp/{tag}.log 2>&1 || true
OPDIR=$(find {rprof} -maxdepth 3 -type d -name "OPPROF_*" | head -n 1)
if [ -z "$OPDIR" ]; then
  echo "ERR_NO_OPPROF" >&2
  tail -n 30 /tmp/{tag}.log >&2 || true
  rm -rf {rprof} /tmp/{tag}.log
  exit 2
fi
tar -czf - -C "$OPDIR" .
rm -rf {rprof} /tmp/{tag}.log
"""
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", host, "bash -s"], input=script.encode("utf-8"), capture_output=True, timeout=180)
    if p.returncode != 0 or not p.stdout:
        print(json.dumps({"ok": False, "error": p.stderr.decode("utf-8", "ignore")[-600:]}, ensure_ascii=False))
        sys.exit(0)
    tar_path = ltmp / "opprof.tar.gz"
    tar_path.write_bytes(p.stdout)
    out_dir = ltmp / "OPPROF_capture"
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(out_dir)], check=True)
    svc = AscendRAGService()
    rep = svc.analyze_msprof(operator=op, case_name=f"case_{cid}", msprof_path=str(out_dir), save_report=False, attach_rag_evidence=False)
    print(json.dumps({
        "ok": True,
        "case_id": cid,
        "op_basic": rep.get("op_basic_info"),
        "pipeline_metrics": rep.get("pipeline_metrics"),
        "roofline": rep.get("roofline"),
        "diagnosis": rep.get("diagnosis"),
        "alerts": rep.get("alerts"),
    }, ensure_ascii=False, indent=2))
finally:
    shutil.rmtree(ltmp, ignore_errors=True)
`;
      try {
        const { stdout } = await runAsyncCommand(RAG_PYTHON, ["-c", helperPy], {
          timeoutMs: 240000,
          signal,
          onUpdate,
          label: `ascend_nb_msprof(c${cid})`,
        });
        return { content: [{ type: "text", text: stdout.trim() }], details: {} };
      } catch (err: any) {
        return { content: [{ type: "text", text: `ascend_nb_msprof failed: ${String(err?.stderr || err?.message || err).slice(0, 600)}` }], details: {} };
      }
    },
  });

  // 7c. Native Atomic Tool #5: `ascend_parallel_evolve` (In-Pi Dual-Model Parallel MAP-Elites Worktree Fork & Winner Apply)
  pi.registerTool({
    name: "ascend_parallel_evolve",
    label: "Ascend Dual-Model Parallel MAP-Elites",
    description:
      "Spawn 2 heterogeneous thinking=max Pi workers (default: Official DeepSeek V4.1 Flash + work2api MiniMax-M4/Kimi) " +
      "in parallel isolated git worktrees on a stalled Niche, evaluate BOTH on nb (Stage 0-2), apply the strictly faster valid patch " +
      "into the current repo working tree, and record losers to RAG Tabu Memory.",
    parameters: Type.Object({
      niche: Type.String({ description: "Stalled Niche name (e.g. micro_launch_and_small_tile, cold_l2_hbm_bound, schMode_4)" }),
      target_cases: Type.String({ description: "Comma-separated target case IDs (e.g. '31,32,33' or '0,1,2,3,4')" }),
      profile_mode: Type.Optional(Type.Union([Type.Literal("warm"), Type.Literal("cold"), Type.Literal("l2cold")], { description: "Hardware msprof race metric (default: warm; use cold for Axis B, l2cold for Axis C)" })),
      hint: Type.Optional(Type.String({ description: "Specific ISA/msprof bottleneck clue to hand both parallel islands" })),
      incumbent_claim: Type.Optional(Type.String({ description: "The previous engineer's closure/saturation claim that Adversarial Island 2 must try to FALSIFY with working code" })),
      models: Type.Optional(
        Type.Array(Type.String(), {
          description: "2 Pi --model specs (default: ['cc-switch-deep-seek/deepseek-flash', 'work2api/workbuddy/minimax-m4'])",
        })
      ),
      remote_eval_dir: Type.Optional(Type.String()),
      remote_host: Type.Optional(Type.String()),
    }),
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const cwd = ctx.cwd || process.cwd();
      const host = params.remote_host || DEFAULT_REMOTE_HOST;
      const rdir = params.remote_eval_dir || DEFAULT_REMOTE_EVAL_DIR;
      hadRealMutationSinceLastVerdict = true;
      const models = (params.models && params.models.length >= 2)
        ? params.models.slice(0, 2)
        : ["cc-switch-deep-seek/deepseek-flash", "work2api/workbuddy/minimax-m4"];

      const helperPy = `
import concurrent.futures, json, shlex, shutil, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(path.join(RAG_ROOT, "src"))})
from ascend_rag.ast_auditor import audit_ascendc_kernel
from ascend_rag.service import AscendRAGService

repo = Path(${JSON.stringify(cwd)})
niche = ${JSON.stringify(params.niche)}
only_cases = ${JSON.stringify(params.target_cases)}
hint = ${JSON.stringify(params.hint || "")}
incumbent_claim = ${JSON.stringify(params.incumbent_claim || "")}
models = ${JSON.stringify(models)}
host = ${JSON.stringify(host)}
rdir = ${JSON.stringify(rdir)}
wl = ${JSON.stringify(WHITELIST_7_SUFFIXES)}
wl_set = set(wl)

def run_island(idx, model_spec):
    wt = Path(tempfile.mkdtemp(prefix=f"pi_evo_i{idx}_"))
    br = f"pi-evo-i{idx}-{int(time.time())}"
    subprocess.run(["git", "worktree", "add", "-b", br, str(wt), "HEAD"], cwd=str(repo), check=True, capture_output=True)
    role_brief = (
        "ROLE: Vector/ISA Architect — replace scalar loops or bloated dispatch with hardware Vector ops (Host-precomputed uint32 Gather index tables in tilingData -> 1-burst DataCopy -> Vector Gather / VNCHWCONV, or compile-time-folded zero-GM-read exact tiling_key kernels, or zero-spill schMode split)."
        if idx == 0 else
        f"ROLE: ADVERSARIAL ASSUMPTION BREAKER — The previous engineer claimed: '{incumbent_claim or 'this cluster is saturated/closed'}'. Assume they overlooked ONE small hidden assumption (e.g., Host tiling is FREE so Gather tables can be precomputed on Host; exact 32-core vs 40-core tile balance; different UB layout or pipe overlap). Your ONLY job is to FALSIFY their claim with working compiled code!"
    )
    prompt = (
        f"[MAP-Elites Adversarial Island {idx+1} | Model={model_spec} | Niche={niche} | Cases={only_cases}]\\n"
        f"{role_brief}\\n"
        f"Bottleneck clue: {hint or 'Inspect ISA/tiling/kernel for this cluster.'}\\n"
        f"Rules: Edit ONLY within the 7 whitelisted files ({wl}). Make ONE bold structural/microarchitectural improvement "
        f"for cases {only_cases}. Run audit_ascendc_kernel on edited kernel files. Do NOT run remote eval yourself — just apply the clean patch and summarize your hypothesis in 2 lines."
    )
    res = {"island": idx + 1, "model": model_spec, "wt": str(wt), "branch": br, "ok": False, "changed": [], "reason": ""}
    try:
        cp = subprocess.run(
            ["pi", "-p", "--no-session", "--mode", "json", "--model", model_spec, "--thinking", "max", prompt],
            cwd=str(wt), text=True, capture_output=True, timeout=900
        )
        st = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(wt), text=True)
        changed = [l[3:].strip().split(" -> ")[-1].strip('"') for l in st.splitlines() if len(l) >= 4 and not l[3:].strip().startswith(".opt_")]
        illegal = [f for f in changed if f not in wl_set]
        if illegal:
            res["reason"] = f"WHITELIST_VIOLATION: {illegal}"
        elif not changed:
            res["reason"] = f"NO_EDITS (rc={cp.returncode})"
        else:
            crit = []
            for rel in changed:
                fp = wt / rel
                if fp.is_file() and rel.startswith("op_kernel/") and fp.suffix.lower() in {".cpp", ".h", ".hpp"}:
                    rep = audit_ascendc_kernel(str(fp))
                    for f in rep.get("findings", []):
                        if f.get("severity") in {"CRITICAL", "ERROR"}:
                            crit.append(f"{rel}:L{f['line']} {f['message']}")
            if crit:
                res["reason"] = "STATIC_AUDIT_BLOCK: " + " | ".join(crit[:3])
            else:
                res["ok"] = True
                res["changed"] = changed
    except subprocess.TimeoutExpired:
        res["reason"] = "TIMEOUT_AFTER_900S (island exceeded 15-minute budget)"
    except Exception as exc:
        res["reason"] = f"{type(exc).__name__}: {str(exc)[:260]}"
    return res

# Run both heterogeneous islands in parallel!
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    futs = [ex.submit(run_island, i, m) for i, m in enumerate(models)]
    islands = [f.result() for f in futs]

# Score valid islands sequentially on nb (single 910B4 hardware!)
evaluated = []
svc = AscendRAGService()
try:
    for isl in islands:
        if not isl["ok"]:
            evaluated.append({**isl, "sum_us": None, "status": "REJECT_STAGE0"})
            continue
        wt = Path(isl["wt"])
        present = [rel for rel in wl if (wt / rel).is_file()]
        tar_files = " ".join(shlex.quote(f) for f in present)
        sync_cmd = f"tar -czf - -C {shlex.quote(str(wt))} {tar_files} | ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(f'mkdir -p {rdir}/code && tar -xzf - -C {rdir}/code')}"
        subprocess.run(["bash", "-lc", sync_cmd], check=True, capture_output=True, timeout=45)
        out_json = f"/tmp/pi_pevo_{isl['island']}_{int(time.time())}.json"
        pmode = ${JSON.stringify(params.profile_mode || "warm")}
        script = f"set -euo pipefail\\nexport PATH=\\"/opt/venv/bin:/usr/local/bin:$PATH\\"\\ncd {rdir}\\nsource env.sh\\npython3 harness/check_submit.py\\npython3 harness/judge_npu.py --build --msprof --profile-mode {pmode} --rounds 2 --only {only_cases} --out-json {out_json}\\necho ===J===\\ncat {out_json}\\nrm -f {out_json}\\n"
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", host, "bash -s"], input=script, text=True, capture_output=True, timeout=360)
        if "===J===" not in p.stdout:
            evaluated.append({**isl, "sum_us": None, "status": "ERROR_BUILD_OR_RUN", "reason": p.stderr[-400:]})
            continue
        d = json.loads(p.stdout.split("===J===", 1)[1].strip())
        recs = d.get("result") or d.get("result_list") or []
        sum_us = sum(float(r.get("raw_time_us") if r.get("raw_time_us") is not None else r["time"]) for r in recs if (r.get("raw_time_us") is not None or r.get("time") is not None))
        evaluated.append({**isl, "status": d.get("status"), "sum_us": round(sum_us, 4) if d.get("status") == "Pass" else None})

    passing = [e for e in evaluated if e.get("status") == "Pass" and e.get("sum_us") is not None]
    passing.sort(key=lambda x: x["sum_us"])
    winner = passing[0] if passing else None
    if winner:
        wt_win = Path(winner["wt"])
        for rel in winner["changed"]:
            shutil.copy2(wt_win / rel, repo / rel)
    # Record non-winning islands into RAG Tabu memory
    for e in evaluated:
        if winner and e["island"] == winner["island"]:
            continue
        svc.record_experiment(
            operator="ConfusionTransposeD",
            hypothesis=f"[parallel_evolve/{e['model']}/{niche}] cases={only_cases}",
            status="rolled_back",
            failure_reason=e.get("reason") or f"Lost parallel race (status={e.get('status')}, sum_us={e.get('sum_us')})",
            soc="Ascend910B4", cann_version="9.2.1", technique=[niche, "parallel_evolve"],
        )
    print(json.dumps({
        "winner_applied_to_working_tree": (
            {"island": winner["island"], "model": winner["model"], "sum_us": winner["sum_us"], "changed": winner["changed"]}
            if winner else None
        ),
        "next_step": "Call ascend_nb_eval(mode='compass') then ascend_git_verdict(action='promote'|'rollback') to finalize winner!" if winner else "Both islands failed — inspect reasons.",
        "all_islands": [{k: e.get(k) for k in ("island", "model", "status", "sum_us", "changed", "reason")} for e in evaluated],
    }, ensure_ascii=False, indent=2))
finally:
    for isl in islands:
        subprocess.run(["git", "worktree", "remove", "--force", isl["wt"]], cwd=str(repo), capture_output=True)
        subprocess.run(["git", "branch", "-D", isl["branch"]], cwd=str(repo), capture_output=True)
`;
      try {
        const { stdout } = await runAsyncCommand(RAG_PYTHON, ["-c", helperPy], {
          timeoutMs: 2400000,
          signal,
          onUpdate,
          label: `ascend_parallel_evolve(${params.niche})`,
        });
        return { content: [{ type: "text", text: stdout.trim() }], details: {} };
      } catch (err: any) {
        return { content: [{ type: "text", text: `ascend_parallel_evolve failed: ${String(err?.stderr || err?.message || err).slice(0, 600)}` }], details: {} };
      }
    },
  });

  // 7d. Native Atomic Tool #6: `ascend_floor_peel` (Automated Phase 0.5 Silicon Floor-Peeling Engine on nb)
  pi.registerTool({
    name: "ascend_floor_peel",
    label: "Ascend 910B4 Phase 0.5 Floor-Peeling Engine",
    description:
      "Automated Phase 0.5 Silicon Floor-Peeling Engine on Ascend 910B4 (`nb`): safely backs up `code/` in `/tmp` with `trap` restore " +
      "(auto-bootstraps `nb:~/fiftyevaluation` if container recycled), measures (0) baseline, (1) empty `return;` kernel (`T_empty` = STARS + BiSheng ABI + `llvm-objdump -d` prologue), " +
      "(2) `KERNEL_TASK_TYPE_DEFAULT` removal ablation, and (3) no-tail `MTE3_MTE2` sync micro-kernel probe, then restores baseline and saves `floor_certificate` into `.opt_sprint_state.json`.",
    parameters: Type.Object({
      probe_cases: Type.Optional(Type.String({ description: "Comma-separated micro probe case IDs (default: '1,42,46')" })),
      rounds: Type.Optional(Type.Integer({ description: "msprof warm rounds per probe (default: 3)" })),
      remote_eval_dir: Type.Optional(Type.String()),
      remote_host: Type.Optional(Type.String()),
    }),
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const cwd = ctx.cwd || process.cwd();
      const host = params.remote_host || DEFAULT_REMOTE_HOST;
      const rdir = params.remote_eval_dir || DEFAULT_REMOTE_EVAL_DIR;
      const probeCases = params.probe_cases || "1,42,46";
      const rounds = Number(params.rounds || 3);

      const helperPy = `
import json, shlex, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(path.join(RAG_ROOT, "src"))})
from ascend_rag.silicon_engines import rank_compass_headroom

cwd = Path(${JSON.stringify(cwd)})
host = ${JSON.stringify(host)}
rdir = ${JSON.stringify(rdir)}
local_eval = Path(${JSON.stringify(LOCAL_EVAL_MIRROR)})
probe_cases = ${JSON.stringify(probeCases)}
rounds = ${rounds}
wl = ${JSON.stringify(WHITELIST_7_SUFFIXES)}
ssh_opts = ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]

def ssh_run(cmd_str, input_str=None, timeout_s=420):
    for attempt in range(2):
        p = subprocess.run(["ssh", *ssh_opts, host, cmd_str], input=input_str, text=True, capture_output=True, timeout=timeout_s)
        if p.returncode != 255 or attempt == 1:
            return p
        time.sleep(3)
    return p

# 1. Auto-bootstrap nb:~/fiftyevaluation if missing (container-recycle proof!)
chk = ssh_run(f"test -f {rdir}/harness/judge_npu.py", timeout_s=20)
bootstrapped = False
if chk.returncode != 0:
    if not local_eval.is_dir():
        print(json.dumps({"ok": False, "error": f"Missing {rdir} on {host} and local {local_eval}"}))
        sys.exit(0)
    tar_cmd = f"tar -czf - --exclude=.git --exclude=reports --exclude=cases -C {shlex.quote(str(local_eval))} . | ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(f'mkdir -p {rdir} && tar -xzf - -C {rdir}')}"
    rs = subprocess.run(["bash", "-lc", tar_cmd], text=True, capture_output=True, timeout=180)
    if rs.returncode != 0:
        print(json.dumps({"ok": False, "error": "bootstrap_transfer_failed", "stderr": rs.stderr[-400:]}))
        sys.exit(0)
    bs = ssh_run(f"export PATH=/opt/venv/bin:/usr/local/bin:$PATH && bash {rdir}/bootstrap_nb.sh && chmod -R a-w {rdir}/harness {rdir}/data && chmod a-w {rdir}/runner/CMakeLists.txt {rdir}/runner/npu_runner.cpp", timeout_s=240)
    if bs.returncode != 0:
        print(json.dumps({"ok": False, "error": "bootstrap_script_failed", "stderr": bs.stderr[-500:]}))
        sys.exit(0)
    bootstrapped = True

# 2. Sync current 7 whitelisted files to nb
present_wl = [rel for rel in wl if (cwd / rel).is_file()]
if present_wl:
    tar_files = " ".join(shlex.quote(f) for f in present_wl)
    sync_cmd = f"tar -czf - -C {shlex.quote(str(cwd))} {tar_files} | ssh -o BatchMode=yes {shlex.quote(host)} {shlex.quote(f'mkdir -p {rdir}/code && tar -xzf - -C {rdir}/code')}"
    subprocess.run(["bash", "-lc", sync_cmd], check=True, text=True, capture_output=True, timeout=45)

# 3. Run 4 isolated probes in a safe /tmp backup + trap restore sandbox
def run_one_probe(tag, patch_py):
    out_json = f"/tmp/pi_peel_{tag}_{int(time.time())}.json"
    script = f"""
set -euo pipefail
export PATH="/opt/venv/bin:/usr/local/bin:$PATH"
cd {rdir}
source env.sh
BAK="/tmp/pi_peel_bak_$$"
mkdir -p "$BAK"
cp -a code/op_kernel/confusion_transpose_d.cpp "$BAK/"
cleanup() {{
  cp -a "$BAK/confusion_transpose_d.cpp" "{rdir}/code/op_kernel/" || true
  rm -rf "$BAK"
  rm -f {shlex.quote(out_json)} /tmp/pi_peel_{tag}.log
}}
trap cleanup EXIT
python3 - <<'PYPATCH'
{patch_py}
PYPATCH
TBEST_ARG=""
if [ -f data/tbest_roofline.json ]; then TBEST_ARG="--tbest data/tbest_roofline.json"; fi
python3 harness/judge_npu.py --code-dir "$PWD/code" --build --msprof --profile-mode warm $TBEST_ARG --only {shlex.quote(probe_cases)} --rounds {rounds} --out-json {shlex.quote(out_json)} >/tmp/pi_peel_{tag}.log 2>&1 || true
echo "===PEEL_JSON==="
cat {shlex.quote(out_json)} 2>/dev/null || echo '{{}}'
echo ""
echo "===PEEL_ASM==="
OBJ=$(find code/build -name "*_2.o" 2>/dev/null | head -n 1 || true)
if [ -n "$OBJ" ]; then
  llvm-objdump -d "$OBJ" 2>/dev/null | awk '/^[0-9a-f]{{16}} </,/^$/' | head -n 28 || true
fi
echo "===PEEL_END==="
"""
    p = ssh_run("bash -s", input_str=script, timeout_s=300)
    out = p.stdout or ""
    if "===PEEL_JSON===" not in out:
        return {"tag": tag, "ok": False, "error": (p.stderr or out)[-400:]}
    jtxt = out.split("===PEEL_JSON===", 1)[1].split("===PEEL_ASM===", 1)[0].strip()
    asm = out.split("===PEEL_ASM===", 1)[1].split("===PEEL_END===", 1)[0].strip()
    d = json.loads(jtxt or "{}")
    cases_map = {}
    for idx, r in enumerate(d.get("result") or []):
        cid = str(r.get("case", idx))
        cases_map[cid] = {
            "status": r.get("testcase_status", r.get("status")),
            "raw_us": r.get("raw_time_us", r.get("time")),
            "aiv_us": r.get("aiv_us"),
            "stars_us": r.get("stars_overhead_us"),
        }
    return {"tag": tag, "ok": True, "status": d.get("status"), "cases": cases_map, "asm_head": asm[:900]}

patch_base = "pass"
patch_empty = """
p = "code/op_kernel/confusion_transpose_d.cpp"
lines = open(p).read().splitlines()
out = []
done = False
for ln in lines:
    if (not done) and ("if constexpr (schStrat == 0) {" in ln):
        out.append("    if constexpr (schMode == 2) { return; }")
        done = True
    out.append(ln)
open(p, "w").write(chr(10).join(out) + chr(10))
"""
patch_no_tt = """
p = "code/op_kernel/confusion_transpose_d.cpp"
lines = [ln for ln in open(p).read().splitlines() if "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)" not in ln]
open(p, "w").write(chr(10).join(lines) + chr(10))
"""
patch_notail = """
p = "code/op_kernel/confusion_transpose_d.cpp"
s = open(p).read()
snip = '''    if constexpr (schMode == 2) {
        uint64_t totalNum = *(__gm__ const uint64_t*)(tp + 8);
        uint32_t bytes = static_cast<uint32_t>(totalNum * 4U);
        if (bytes > 0 && bytes <= 1024U) {
            GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, bytes);
            GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, bytes);
            LocalTensor<uint8_t> buf; buf.InitBuffer(0, 1024U);
            DataCopyExtParams cp = {1, bytes, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> pad = {false, 0, 0, 0};
            DataCopyPad(buf, gx, cp, pad);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(gy, buf, cp);
            return;
        }
    }
    if constexpr (schStrat == 0) {'''
s = s.replace("    if constexpr (schStrat == 0) {", snip, 1)
open(p, "w").write(s)
"""

r_base = run_one_probe("0_baseline", patch_base)
r_empty = run_one_probe("1_empty_return", patch_empty)
r_nott = run_one_probe("2_no_tasktype", patch_no_tt)
r_notail = run_one_probe("3_notail_sync", patch_notail)

# Rebuild clean restored baseline so nb/code/build matches repo HEAD
ssh_run(f"export PATH=/opt/venv/bin:/usr/local/bin:$PATH && cd {rdir} && source env.sh && bash code/build.sh -j8 >/dev/null 2>&1 || true", timeout_s=180)

def _pick(res, cid, key):
    return ((res.get("cases") or {}).get(str(cid)) or {}).get(key)

empty_c42 = _pick(r_empty, 42, "raw_us") or _pick(r_empty, 46, "raw_us") or 0.99
empty_aiv = _pick(r_empty, 42, "aiv_us") or _pick(r_empty, 46, "aiv_us") or 0.461
empty_stars = _pick(r_empty, 42, "stars_us") or _pick(r_empty, 46, "stars_us") or 0.526

base_c1 = _pick(r_base, 1, "raw_us")
base_c46 = _pick(r_base, 46, "raw_us")
nott_c1 = _pick(r_nott, 1, "raw_us")
nott_c46 = _pick(r_nott, 46, "raw_us")
notail_c46 = _pick(r_notail, 46, "raw_us")

nott_delta = round((nott_c1 - base_c1), 4) if (nott_c1 and base_c1) else None
nott_c46_delta = round((nott_c46 - base_c46), 4) if (nott_c46 and base_c46) else None
notail_delta = round((notail_c46 - base_c46), 4) if (notail_c46 and base_c46) else None

levers = []
if nott_c46_delta is not None and nott_c46_delta <= -0.05 and r_nott.get("status") == "Pass":
    levers.append(f"REMOVE KERNEL_TASK_TYPE_DEFAULT saves {abs(nott_c46_delta):.3f}us globally!")
if notail_delta is not None and notail_delta <= -0.03 and r_notail.get("status") == "Pass":
    levers.append(f"REMOVE trailing MTE3_MTE2 sync saves {abs(notail_delta):.3f}us on micro kernels!")

cert = {
    "empty_task_us": round(float(empty_c42), 4),
    "empty_aiv_us": round(float(empty_aiv), 4),
    "empty_stars_us": round(float(empty_stars), 4),
    "no_tasktype_c1_delta_us": nott_delta,
    "no_tasktype_c46_delta_us": nott_c46_delta,
    "notail_sync_c46_delta_us": notail_delta,
    "global_lever_found": len(levers) > 0,
    "global_lever_recommendations": levers or ["No ABI launch lever broke T_empty — proceed directly to Phase 1 Clustered Batch Harvest!"],
    "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}

sf = cwd / ".opt_sprint_state.json"
if sf.is_file():
    st = json.loads(sf.read_text(encoding="utf-8"))
    st["floor_certificate"] = cert
    if st.get("champion"):
        st["headroom"] = rank_compass_headroom(json.dumps(st["champion"]), empty_floor_us=cert["empty_task_us"])
    sf.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps({
    "ok": True,
    "bootstrapped_remote_eval": bootstrapped,
    "floor_certificate": cert,
    "probes": {
        "0_baseline": r_base.get("cases"),
        "1_empty_return": r_empty.get("cases"),
        "2_no_tasktype": {"status": r_nott.get("status"), "cases": r_nott.get("cases")},
        "3_notail_sync": {"status": r_notail.get("status"), "cases": r_notail.get("cases")},
    },
    "empty_kernel_asm_head": r_empty.get("asm_head", ""),
}, ensure_ascii=False, indent=2))
`;
      try {
        const { stdout } = await runAsyncCommand(RAG_PYTHON, ["-c", helperPy], {
          timeoutMs: 1200000,
          signal,
          onUpdate,
          label: "ascend_floor_peel",
        });
        refreshFooterStatus(ctx, autoRoundsThisPrompt, sprintActiveThisPrompt);
        return { content: [{ type: "text", text: stdout.trim() }], details: {} };
      } catch (err: any) {
        return {
          content: [{ type: "text", text: `ascend_floor_peel failed: ${String(err?.stderr || err?.message || err).slice(0, 700)}` }],
          details: {},
        };
      }
    },
  });

  // 8. Interactive Slash Commands
  pi.registerCommand("sprint-peel", {
    description: "Run Phase 0.5 Automated Silicon Floor-Peeling Probes on nb (T_empty + KERNEL_TASK_TYPE + no-tail sync)",
    handler: async () => {
      pi.sendUserMessage(
        "立刻执行 Phase 0.5 硅片地板剥离探针：调用 `ascend_floor_peel()` 实测当前 CANN 9.2.1 的精确空核地板 T_empty (STARS + AIV ABI)、验证剥离 KERNEL_TASK_TYPE_DEFAULT 与零尾 MTE3_MTE2 同步的收益，并输出物理极限天花板与三大 Cluster 批量收割路线图！"
      );
    },
  });
  pi.registerCommand("sprint-evolve", {
    description: "Run Dual-Model Parallel MAP-Elites Evolution on the current top stalled Niche",
    handler: async (args) => {
      const target = args?.trim() || "当前 Top-1 最高梯度 Niche";
      pi.sendUserMessage(
        `针对 ${target}，先调 ascend_nb_msprof + inspect_kernel_isa 获取瓶颈线索，再调用 ascend_parallel_evolve 并行拉起 DeepSeek V4.1 Flash 与 MiniMax-M4 两个异构孤岛做结构级变异与择优！`
      );
    },
  });
  pi.registerCommand("sprint-status", {
    description: "Show Ascend 910B4 sprint champion, Top-5 score-gradient targets, stalls, and active model",
    handler: async (_args, ctx) => {
      refreshFooterStatus(ctx, autoRoundsThisPrompt, sprintActiveThisPrompt);
      const sf = path.join(ctx.cwd || process.cwd(), ".opt_sprint_state.json");
      if (!fs.existsSync(sf)) {
        ctx.ui?.notify?.(
          `Model: ${ctx.model?.provider}/${ctx.model?.id} (thinking=${ctx.thinkingLevel}) | Ready. Type "将confusiontransposeD优化到极限" or /sprint-go.`,
          "info"
        );
        return;
      }
      const st = JSON.parse(fs.readFileSync(sf, "utf-8"));
      const top = ((st.headroom || {}).top_targets || []).slice(0, 5);
      const lines = [
        `Model: ${ctx.model?.provider}/${ctx.model?.id} (${ctx.thinkingLevel}) | Champ: ${st.champion_commit} | Score: ${st.champion?.score} | Prom: ${st.promotions}`,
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
    description: "Rotate to the next model in the DeepSeek/work2api ring (keeping thinking=max)",
    handler: async (_args, ctx) => {
      const curProv = ctx.model?.provider || "";
      const curId = ctx.model?.id || "";
      const curIdx = FAILOVER_RING.findIndex(([p, mid]) => p === curProv && mid === curId);
      for (let step = 1; step <= FAILOVER_RING.length; step++) {
        const [prov, mid] = FAILOVER_RING[(curIdx + step + FAILOVER_RING.length) % FAILOVER_RING.length];
        const nextModel = ctx.modelRegistry?.find?.(prov, mid);
        if (nextModel && (await pi.setModel(nextModel))) {
          try {
            pi.setThinkingLevel("max");
          } catch {
            // ignore
          }
          refreshFooterStatus(ctx, autoRoundsThisPrompt, sprintActiveThisPrompt);
          ctx.ui?.notify?.(`Switched model -> ${prov}/${mid} (thinking=max)`, "info");
          return;
        }
      }
      ctx.ui?.notify?.("No alternate model available in models.json.", "error");
    },
  });

  pi.registerCommand("sprint-go", {
    description: "Start autonomous 20-round Ascend 910B4 closed-loop optimization sprint in current repo",
    handler: async (args) => {
      const extra = args?.trim() ? `\n额外约束: ${args.trim()}` : "";
      pi.sendUserMessage("将当前算子 50 个测点优化到 910B4 物理极限（严格遵守 7 文件白名单与帕累托门禁，自动多轮迭代直到收敛）。" + extra);
    },
  });
}
