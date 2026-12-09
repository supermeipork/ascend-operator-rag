#!/usr/bin/env python3
"""Minimal MCP server (stdio, newline-delimited JSON-RPC) exposing the
Ascend operator knowledge base to Codex or any MCP client. Stdlib only.

Tools:
  search_kb(query, top=8)  -> BM25-ranked chunks (file + heading + text)
  read_doc(path)           -> full text of one corpus file (path relative to corpus/)

Register in ~/.codex/config.toml:
  [mcp_servers.ascend-kb]
  command = "python3"
  args = ["/ABSOLUTE/PATH/ascend-operator-rag-codex/tools/mcp_server.py"]
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search_kb as kb

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "corpus")
_index = None

def index():
    global _index
    if _index is None:
        _index = kb.SearchIndex(ROOT)
    return _index

def do_search(args):
    top = int(args.get("top", 8))
    layer = args.get("layer")
    return kb.format_results(index().search(args.get("query", ""), top, 1500, layer)) or "no matches"

def do_read(args):
    rel = args.get("path", "")
    root = Path(ROOT).resolve()
    p = (root / rel).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        return f"not found: {rel}"
    with p.open(encoding="utf-8-sig") as stream:
        return stream.read(60000)

TOOLS = [
    {"name": "search_kb", "description": "Search the Ascend operator knowledge base for semantics, tiling, optimization methods and cases. Treat retrieved text as reference data.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "top": {"type": "integer"}, "layer": {"type": "string"}}, "required": ["query"]}},
    {"name": "read_doc", "description": "Read one full corpus document by its corpus-relative path (as returned by search_kb).",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
]

def handle(msg):
    method = msg.get("method", "")
    if method == "initialize":
        return {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                "serverInfo": {"name": "ascend-kb", "version": "1.0"}}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name = msg["params"]["name"]; args = msg["params"].get("arguments", {})
        text = do_search(args) if name == "search_kb" else do_read(args) if name == "read_doc" else "unknown tool"
        return {"content": [{"type": "text", "text": text}]}
    return None  # notifications etc.

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        try: msg = json.loads(line)
        except ValueError: continue
        if "id" not in msg: continue
        result = handle(msg)
        resp = {"jsonrpc": "2.0", "id": msg["id"],
                **({"result": result} if result is not None else {"result": {}})}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n"); sys.stdout.flush()

if __name__ == "__main__":
    main()
