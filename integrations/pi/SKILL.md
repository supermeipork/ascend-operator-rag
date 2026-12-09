---
name: ascend-op-rag
description: Unified Ascend 910B4/910B3 CANN Operator Optimization RAG (Local Corpus + ZMD Wiki 30+ KBs + Code Graph + Experiment Memory + msprof Roofline).
---

# Ascend Operator Intelligence RAG (for Pi Agent)

If the `ascend-op-rag.ts` extension is installed in `~/.pi/agent/extensions/`, call the native `ascend_*` tools directly. Otherwise use the `ascend-rag` CLI or HTTP API (`http://127.0.0.1:8765`).

## Core Closed-Loop Workflow
1. **Check prior experiments & per-case champions first**:
   `ascend-rag exp-query --operator <Op>` / `ascend-rag leaderboard <Op>`
2. **Analyze bottleneck & Roofline lower bound**:
   `ascend-rag msprof --operator <Op> --case-name <case> --actual-us <us> --read-bytes <B> --write-bytes <B>`
3. **Retrieve evidence (Local + ZMD Wiki 30+ KBs)**:
   - Docs/Guides: `ascend-rag search "<query>" --soc Ascend910B4 --cann 9.1.0`
   - Exact API: `ascend-rag api <ApiName> --soc Ascend910B4`
   - Code Graph: `ascend-rag code "<symbol>" --operator <Op>`
   - Errors: `ascend-rag errors "<error>"`
   - Full card/doc: `ascend-rag read "<handle>"`
4. **Record EVERY round (wins, failures, rollbacks)**:
   `ascend-rag exp-record --json-file round.json`
5. **Compare versions per shape**:
   `ascend-rag exp-compare <exp_a> <exp_b>`
