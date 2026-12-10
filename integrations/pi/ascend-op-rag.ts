/**
 * Pi Coding Agent Extension for Unified Ascend Operator Intelligence RAG.
 *
 * Install:
 *   cp integrations/pi/ascend-op-rag.ts ~/.pi/agent/extensions/ascend-op-rag.ts
 *
 * Works out-of-the-box via CLI (`ascend-rag`) or connects to a running HTTP server
 * if `ASCEND_RAG_URL` (default http://127.0.0.1:8765) is reachable.
 */
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const RAG_ROOT = process.env.ASCEND_RAG_ROOT || new URL("../..", import.meta.url).pathname.replace(/\/$/, "");
const RAG_BIN = process.env.ASCEND_RAG_BIN || "ascend-rag";
const RAG_URL = process.env.ASCEND_RAG_URL || "http://127.0.0.1:8765";

async function callMcpOrCli(toolName: string, args: Record<string, unknown>): Promise<string> {
  // Fast path: if HTTP/Streamable MCP daemon is running, call POST /mcp directly (~5ms, warm vector cache)
  try {
    const res = await fetch(`${RAG_URL}/mcp`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: Date.now(),
        method: "tools/call",
        params: { name: toolName, arguments: args },
      }),
      signal: AbortSignal.timeout(15000),
    });
    if (res.ok) {
      const payload: any = await res.json();
      const text = payload?.result?.content?.[0]?.text;
      if (typeof text === "string") return text;
    }
  } catch {
    // Fallback to one-shot stdio MCP call via python3
  }

  const req = JSON.stringify({
    jsonrpc: "2.0",
    id: 1,
    method: "tools/call",
    params: { name: toolName, arguments: args },
  });
  const { stdout } = await execFileAsync(
    "python3",
    [
      "-c",
      `import json, sys; sys.path.insert(0, sys.argv[2]); ` +
        `from ascend_rag.service import AscendRAGService; from ascend_rag.mcp_server import dispatch_jsonrpc; ` +
        `msg = json.loads(sys.argv[1]); resp = dispatch_jsonrpc(AscendRAGService(), msg); ` +
        `print(resp['result']['content'][0]['text'])`,
      req,
      `${RAG_ROOT}/src`,
    ],
    { maxBuffer: 10 * 1024 * 1024, timeout: 60000 }
  );
  return stdout.trim();
}

export default function ascendOperatorRagExtension(pi: any) {
  const register = (name: string, label: string, description: string, parameters: Record<string, unknown>, mcpTool: string) => {
    pi.registerTool({
      name,
      label,
      description,
      parameters,
      async execute(_toolCallId: string, params: Record<string, unknown>) {
        const text = await callMcpOrCli(mcpTool, params || {});
        return {
          content: [{ type: "text", text }],
          details: { tool: mcpTool, bin: RAG_BIN },
        };
      },
    });
  };

  register(
    "ascend_build_brief",
    "Ascend Optimization Decision Brief",
    "FIRST-PRINCIPLES ENTRY POINT: Pass Hardware State Vector (operator, case_name, shape, dtype, actual_us, read_bytes, write_bytes, msprof_metrics) -> compressed zero-noise Decision Brief (Empirical 910B4 Roofline + Tabu List + Cross-Op Motif Causal Rules + Tier-5 CANN 9.2.1 Header Guardrails).",
    {
      type: "object",
      properties: {
        operator: { type: "string" },
        case_name: { type: "string" },
        shape: { type: "string" },
        dtype: { type: "string" },
        motif: { type: "string" },
        actual_us: { type: "number" },
        read_bytes: { type: "number" },
        write_bytes: { type: "number" },
        flops: { type: "number" },
        compute_unit: { type: "string" },
        cache_mode: { type: "string" },
        msprof_metrics: { type: "object" },
        msprof_path: { type: "string" },
        relevant_apis: { type: "array" },
        notes: { type: "string" },
      },
      required: ["operator"],
    },
    "build_optimization_brief"
  );

  register(
    "ascend_audit_kernel",
    "Ascend Static Kernel Auditor",
    "Pre-compile Tree-sitter C++ AST microarchitecture audit: 192KB UB budget, 32B alignment, 512B Bank-Group conflicts, PipeBarrier in loops, SetFlag/WaitFlag balance, hot-loop scalar div/mod, 910B4 BF16/Transpose dtype rules.",
    {
      type: "object",
      properties: {
        code_or_path: { type: "string" },
        soc: { type: "string" },
        dtype: { type: "string" },
      },
      required: ["code_or_path"],
    },
    "audit_ascendc_kernel"
  );

  register(
    "ascend_lookup_header",
    "Ascend Tier-5 CANN 9.2.1 Header Truth",
    "Exact lookup against real CANN 9.2.1 AscendC C++ headers (8,703 APIs, 2,166 structs) and official Ascend910B4.ini intrinsic dtypes.",
    {
      type: "object",
      properties: {
        query: { type: "string" },
        kind: { type: "string" },
        limit: { type: "number" },
      },
      required: ["query"],
    },
    "lookup_cann_header"
  );

  register(
    "ascend_match_rules",
    "Ascend Causal Rule Cards",
    "Match Conditional Causal Rule Cards by Motif & Bottleneck for cross-operator optimization transfer.",
    {
      type: "object",
      properties: {
        operator: { type: "string" },
        motif: { type: "string" },
        bottleneck: { type: "string" },
        query: { type: "string" },
        limit: { type: "number" },
      },
    },
    "match_causal_rules"
  );

  register(
    "ascend_search_docs",
    "Ascend RAG Search",
    "5-way hybrid search across local Ascend corpus + ZMD Wiki 30+ KBs (35,156+ cards) with SoC/CANN compatibility reranking.",
    {
      type: "object",
      properties: {
        query: { type: "string" },
        soc: { type: "string" },
        cann_version: { type: "string" },
        layer: { type: "string" },
        domain: { type: "string" },
        technology: { type: "string" },
        match: { type: "string", enum: ["text", "literal"] },
        top: { type: "number" },
      },
      required: ["query"],
    },
    "search_cann_docs"
  );

  register(
    "ascend_find_api",
    "Ascend API Lookup",
    "Exact AscendC/CANN API constraints, alignment rules, Code Graph callers, ZMD guides & experiments.",
    {
      type: "object",
      properties: {
        api_name: { type: "string" },
        soc: { type: "string" },
        cann_version: { type: "string" },
        operator: { type: "string" },
      },
      required: ["api_name"],
    },
    "find_api_usage"
  );

  register(
    "ascend_search_code",
    "Ascend Code & Graph Search",
    "Search AscendC/C++/Triton code + Code Knowledge Graph (Host Tiling <-> TilingData <-> Kernel <-> APIs).",
    {
      type: "object",
      properties: {
        query: { type: "string" },
        operator: { type: "string" },
        kind: { type: "string" },
        top: { type: "number" },
      },
      required: ["query"],
    },
    "search_ascend_code"
  );

  register(
    "ascend_search_patterns",
    "Ascend Operator Patterns",
    "Search operator optimization patterns, curated cases & historical experiments by operator or bottleneck.",
    {
      type: "object",
      properties: {
        query: { type: "string" },
        operator: { type: "string" },
        bottleneck: { type: "string" },
        evidence_min: { type: "string" },
      },
      required: ["query"],
    },
    "search_operator_patterns"
  );

  register(
    "ascend_search_errors",
    "Ascend Error Diagnosis",
    "Diagnose compile/runtime/AICore/EZ errors across local error signatures + ZMD troubleshooting.",
    {
      type: "object",
      properties: {
        error_text: { type: "string" },
        operator: { type: "string" },
      },
      required: ["error_text"],
    },
    "search_errors"
  );

  register(
    "ascend_read_doc",
    "Ascend Read Document",
    "Read full text of a local doc, zmd:<path> card (auto-cached), or experiments/<id>.",
    {
      type: "object",
      properties: {
        handle: { type: "string" },
        max_chars: { type: "number" },
      },
      required: ["handle"],
    },
    "read_document"
  );

  register(
    "ascend_analyze_msprof",
    "Ascend msprof & Roofline",
    "Compute 910B4/910B3/910C Roofline T_min, efficiency %, diagnose bottlenecks & attach matching RAG playbooks.",
    {
      type: "object",
      properties: {
        operator: { type: "string" },
        case_name: { type: "string" },
        soc: { type: "string" },
        actual_us: { type: "number" },
        read_bytes: { type: "number" },
        write_bytes: { type: "number" },
        flops: { type: "number" },
        compute_unit: { type: "string" },
        dtype: { type: "string" },
        metrics: { type: "object" },
        msprof_path: { type: "string" },
      },
      required: ["operator"],
    },
    "analyze_msprof"
  );

  register(
    "ascend_query_experiments",
    "Ascend Experiment Memory Query",
    "Query past optimization experiments (wins, failures, rollbacks, per-shape latencies).",
    {
      type: "object",
      properties: {
        operator: { type: "string" },
        status: { type: "string" },
        technique: { type: "string" },
        query: { type: "string" },
        include_shapes: { type: "boolean" },
        limit: { type: "number" },
      },
    },
    "query_experiments"
  );

  register(
    "ascend_record_experiment",
    "Ascend Record Experiment",
    "Record an optimization experiment (success, failed, or rolled_back) with git_commit, hypothesis, per_shape_results, failure_reason.",
    {
      type: "object",
      properties: {
        operator: { type: "string" },
        hypothesis: { type: "string" },
        modification: { type: "string" },
        status: { type: "string" },
        git_commit: { type: "string" },
        parent_commit: { type: "string" },
        git_diff: { type: "string" },
        correctness: { type: "string" },
        baseline_us: { type: "number" },
        candidate_us: { type: "number" },
        failure_reason: { type: "string" },
        bottleneck: { type: "string" },
        per_shape_results: { type: "array" },
        notes: { type: "string" },
      },
      required: ["operator", "hypothesis", "modification", "status"],
    },
    "record_experiment"
  );

  register(
    "ascend_compare_experiments",
    "Ascend Compare Experiments",
    "Compare two experiments/commits across all test cases (wins & regressions).",
    {
      type: "object",
      properties: {
        exp_a: { type: "string" },
        exp_b: { type: "string" },
      },
      required: ["exp_a", "exp_b"],
    },
    "compare_experiments"
  );

  register(
    "ascend_leaderboard",
    "Ascend Case Leaderboard",
    "Get the Per-Case Champion Leaderboard for an operator.",
    {
      type: "object",
      properties: {
        operator: { type: "string" },
        soc: { type: "string" },
      },
      required: ["operator"],
    },
    "get_case_leaderboard"
  );

  register(
    "ascend_index_repo",
    "Ascend Index Local Repo",
    "Incrementally index a local C++/AscendC/Python operator git repository into the Code Knowledge Graph & FTS5 search.",
    {
      type: "object",
      properties: {
        repo_path: { type: "string" },
        operator_hint: { type: "string" },
      },
      required: ["repo_path"],
    },
    "index_repository"
  );

  register(
    "ascend_discover",
    "Ascend Discover RAG Sources",
    "Inspect coverage across local corpus, Code Graph, Experiment DB, and ZMD Wiki 30+ federated knowledge bases.",
    {
      type: "object",
      properties: {
        include_zmd_remote: { type: "boolean" },
      },
    },
    "discover_sources"
  );
}
