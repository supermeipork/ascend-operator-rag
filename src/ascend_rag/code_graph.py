"""Code Knowledge Graph extractor & query engine for AscendC / C++ / Python operator code."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .db import get_connection

KNOWN_ASCENDC_APIS = {
    "DataCopy", "DataCopyPad", "DataCopyExtParams", "DataCopyPadExtParams", "DataCopyParams",
    "DataCopyCO12Dst", "Fixpipe", "LoadData", "Mmad", "Matmul",
    "TPipe", "TQue", "TBuf", "GlobalTensor", "LocalTensor", "TPosition",
    "InitBuffer", "AllocTensor", "FreeTensor", "EnQue", "DeQue",
    "SetFlag", "WaitFlag", "PipeBarrier", "SyncAll", "SetAtomicAdd", "SetAtomicNone",
    "GetBlockIdx", "GetBlockNum", "GET_TILING_DATA", "REGISTER_TILING_DEFAULT",
    "BEGIN_TILING_DATA_DEF", "TILING_DATA_FIELD_DEF", "END_TILING_DATA_DEF",
    "Add", "Sub", "Mul", "Div", "Adds", "Muls", "Axpy", "Exp", "Ln", "Sqrt", "Rsqrt", "Reciprocal",
    "Max", "Min", "Maxs", "Mins", "Abs", "Cast", "Compare", "Select", "Duplicate",
    "ReduceSum", "ReduceMax", "ReduceMin", "WholeReduceSum", "WholeReduceMax", "BlockReduceSum",
    "Gather", "GatherMask", "Transpose", "Broadcast", "Brcb", "ShiftLeft", "ShiftRight",
    "SoftMax", "LayerNorm", "RmsNorm", "InitOutput", "KernelLaunch", "aclnn",
}

API_PATTERN = re.compile(r"\b(" + "|".join(sorted(KNOWN_ASCENDC_APIS, key=len, reverse=True)) + r")\b")
TILING_DEF_RE = re.compile(r"BEGIN_TILING_DATA_DEF\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")
STRUCT_CLASS_RE = re.compile(r"\b(?:struct|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
CPP_FUNC_RE = re.compile(
    r"(?:__aicore__\s+|__global__\s+|inline\s+|static\s+|ge::graphStatus\s+|void\s+|int\s+|bool\s+|auto\s+)+"
    r"([A-Za-z_][A-Za-z0-9_:]*)\s*\(([^;\n{}]{0,240})\)\s*(?:const\s*)?\{"
)
PY_DEF_RE = re.compile(r"^(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^:\n]*\))?:", re.MULTILINE)
FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(")
CALL_STOPWORDS = {"if", "for", "while", "switch", "return", "sizeof", "static_cast", "reinterpret_cast", "printf", "std", "min", "max", "assert", "len", "range", "print", "dict", "list", "set", "int", "float", "str"}


def _classify_symbol_kind(name: str, context: str) -> str:
    nl = name.lower()
    if "tilingdata" in nl or "tiling_data" in nl:
        return "tiling_struct"
    if "tiling" in nl and ("func" in nl or "ge::graphstatus" in context.lower() or "tilingcontext" in context.lower()):
        return "tiling_func"
    if "kernel" in nl or "__global__" in context or "__aicore__" in context:
        if "class " in context or "struct " in context:
            return "kernel_class"
        return "kernel_func"
    if "infershape" in nl:
        return "infershape_func"
    if "class " in context or "struct " in context:
        return "struct"
    return "function"


def extract_code_symbols_from_text(
    code: str,
    file_path: str,
    abs_path: str = "",
    language: str = "ascendc",
    operator: str = "",
    base_line: int = 1,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, str]]]:
    """Extract symbols and dependency edges from a C++/AscendC/Python snippet or file."""
    symbols: list[dict[str, Any]] = []
    edges: list[tuple[str, str, str, str]] = []
    lines = code.splitlines()

    def line_of(offset: int) -> int:
        return base_line + code.count("\n", 0, offset)

    # 1. BEGIN_TILING_DATA_DEF structs
    for m in TILING_DEF_RE.finditer(code):
        name = m.group(1)
        ln = line_of(m.start())
        end_idx = code.find("END_TILING_DATA_DEF", m.end())
        snippet = code[m.start() : (end_idx + 20 if end_idx != -1 else m.start() + 600)][:900]
        sym_key = f"{file_path}::tiling_struct::{name}"
        symbols.append({
            "symbol_key": sym_key,
            "name": name,
            "kind": "tiling_struct",
            "language": language,
            "file_path": file_path,
            "abs_path": abs_path,
            "line_start": ln,
            "line_end": ln + snippet.count("\n"),
            "operator": operator,
            "signature": f"BEGIN_TILING_DATA_DEF({name})",
            "snippet": snippet,
            "apis_used": [],
        })

    # 2. C++ structs / classes
    for m in STRUCT_CLASS_RE.finditer(code):
        name = m.group(1)
        if len(name) < 3 or name in {"public", "private", "protected", "override"}:
            continue
        ln = line_of(m.start())
        snippet = code[m.start() : m.start() + 900]
        kind = _classify_symbol_kind(name, snippet[:160])
        apis = sorted(set(API_PATTERN.findall(snippet)))
        sym_key = f"{file_path}::{kind}::{name}"
        symbols.append({
            "symbol_key": sym_key,
            "name": name,
            "kind": kind,
            "language": language,
            "file_path": file_path,
            "abs_path": abs_path,
            "line_start": ln,
            "line_end": ln + snippet.count("\n"),
            "operator": operator,
            "signature": lines[ln - base_line].strip()[:180] if 0 <= (ln - base_line) < len(lines) else name,
            "snippet": snippet[:900],
            "apis_used": apis,
        })
        for api in apis:
            edges.append((sym_key, f"api::{api}", "USES_API", file_path))

    # 3. C++ / AscendC functions
    if language in {"cpp", "c++", "c", "h", "hpp", "ascendc", "cu", ""}:
        for m in CPP_FUNC_RE.finditer(code):
            raw_name = m.group(1)
            name = raw_name.split("::")[-1]
            if name in CALL_STOPWORDS or len(name) < 2:
                continue
            ln = line_of(m.start())
            body = code[m.start() : m.start() + 1400]
            kind = _classify_symbol_kind(raw_name, body[:200])
            apis = sorted(set(API_PATTERN.findall(body)))
            sym_key = f"{file_path}::{kind}::{raw_name}"
            symbols.append({
                "symbol_key": sym_key,
                "name": raw_name,
                "kind": kind,
                "language": language or "ascendc",
                "file_path": file_path,
                "abs_path": abs_path,
                "line_start": ln,
                "line_end": ln + body.count("\n"),
                "operator": operator,
                "signature": f"{raw_name}({m.group(2).strip()})"[:200],
                "snippet": body[:1000],
                "apis_used": apis,
            })
            for api in apis:
                edges.append((sym_key, f"api::{api}", "USES_API", file_path))
            # Tiling read/write links
            for td_m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*TilingData)\b", body):
                td_name = td_m.group(1)
                rel = "WRITES_TILING" if kind == "tiling_func" else "READS_TILING"
                edges.append((sym_key, f"symbol::{td_name}", rel, file_path))
            # Direct calls
            for call_m in CALL_RE.finditer(body[len(m.group(0)) :]):
                callee = call_m.group(1)
                if callee not in CALL_STOPWORDS and callee != name and callee not in KNOWN_ASCENDC_APIS:
                    edges.append((sym_key, f"symbol::{callee}", "CALLS", file_path))

    # 4. Python defs/classes (Triton-Ascend / tests / tiling scripts)
    if language in {"python", "py"}:
        for m in PY_DEF_RE.finditer(code):
            name = m.group(1)
            if len(name) < 2:
                continue
            ln = line_of(m.start())
            body = code[m.start() : m.start() + 1000]
            kind = "kernel_func" if "@triton.jit" in code[max(0, m.start() - 120) : m.start()] else "function"
            apis = sorted(set(API_PATTERN.findall(body)))
            sym_key = f"{file_path}::{kind}::{name}"
            symbols.append({
                "symbol_key": sym_key,
                "name": name,
                "kind": kind,
                "language": "python",
                "file_path": file_path,
                "abs_path": abs_path,
                "line_start": ln,
                "line_end": ln + body.count("\n"),
                "operator": operator,
                "signature": f"{name}{m.group(2) or '()'}"[:200],
                "snippet": body[:900],
                "apis_used": apis,
            })
            for api in apis:
                edges.append((sym_key, f"api::{api}", "USES_API", file_path))

    return symbols, edges


def extract_from_markdown(md_text: str, file_path: str, abs_path: str = "", operator: str = "") -> tuple[list[dict[str, Any]], list[tuple[str, str, str, str]]]:
    """Extract code symbols from fenced code blocks inside markdown corpus files."""
    all_syms: list[dict[str, Any]] = []
    all_edges: list[tuple[str, str, str, str]] = []
    for m in FENCED_CODE_RE.finditer(md_text):
        lang = (m.group(1) or "").strip().lower()
        code = m.group(2)
        if lang not in {"cpp", "c++", "c", "h", "hpp", "ascendc", "python", "py", ""}:
            continue
        if len(code) < 40:
            continue
        base_line = md_text.count("\n", 0, m.start()) + 2
        syms, edges = extract_code_symbols_from_text(
            code,
            file_path=file_path,
            abs_path=abs_path,
            language=lang or "ascendc",
            operator=operator,
            base_line=base_line,
        )
        all_syms.extend(syms)
        all_edges.extend(edges)
    return all_syms, all_edges


def upsert_symbols_and_edges(conn, symbols: list[dict[str, Any]], edges: list[tuple[str, str, str, str]]) -> tuple[int, int]:
    sym_count = 0
    edge_count = 0
    seen_keys = set()
    for s in symbols:
        if s["symbol_key"] in seen_keys:
            continue
        seen_keys.add(s["symbol_key"])
        conn.execute(
            """
            INSERT INTO code_symbols(
                symbol_key, name, kind, language, file_path, abs_path,
                line_start, line_end, operator, signature, snippet, apis_used, metadata_json
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}')
            ON CONFLICT(symbol_key) DO UPDATE SET
                signature=excluded.signature, snippet=excluded.snippet, apis_used=excluded.apis_used,
                operator=CASE WHEN excluded.operator != '' THEN excluded.operator ELSE code_symbols.operator END
            """,
            (
                s["symbol_key"], s["name"], s["kind"], s["language"], s["file_path"], s["abs_path"],
                s["line_start"], s["line_end"], s["operator"], s["signature"], s["snippet"],
                json.dumps(s["apis_used"], ensure_ascii=False),
            ),
        )
        sym_count += 1

    for src, dst, rel, fp in edges:
        conn.execute(
            "INSERT OR IGNORE INTO code_edges(src_symbol, dst_symbol, relation, file_path) VALUES(?, ?, ?, ?)",
            (src, dst, rel, fp),
        )
        edge_count += 1
    return sym_count, edge_count


def index_repository(db_path: Path, repo_path: Path, operator_hint: str = "") -> dict[str, Any]:
    """Index a local C++/AscendC/Python operator source repository into Code Graph + documents."""
    from .db import tokenize_for_fts
    from .ingest import extract_metadata_tags

    repo_path = repo_path.resolve()
    if not repo_path.exists():
        return {"error": f"Repository path not found: {repo_path}"}

    exts = {".cpp", ".cc", ".cxx", ".h", ".hpp", ".c", ".py", ".cu"}
    ignore_dirs = {".git", "build", "build_out", "__pycache__", "node_modules", ".venv", "venv"}
    conn = get_connection(db_path)
    total_files = 0
    total_syms = 0
    total_edges = 0
    try:
        for p in sorted(repo_path.rglob("*")):
            if any(part in ignore_dirs for part in p.parts):
                continue
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not text.strip() or len(text) > 500_000:
                continue
            rel = f"repo/{repo_path.name}/{p.relative_to(repo_path).as_posix()}"
            lang = "python" if p.suffix.lower() == ".py" else "ascendc"
            meta = extract_metadata_tags(text, rel)
            op = operator_hint or (meta["operators"][0] if meta["operators"] else "")
            if lang == "ascendc":
                from .ast_auditor import extract_cpp_ast_symbols
                syms, edges = extract_cpp_ast_symbols(text, rel, str(p), op)
            else:
                syms, edges = extract_code_symbols_from_text(text, rel, str(p), lang, op, base_line=1)
            sc, ec = upsert_symbols_and_edges(conn, syms, edges)
            total_syms += sc
            total_edges += ec
            total_files += 1

            # Also index source file into unified documents for full-text/symbol search
            chunk_size = 4000
            for idx in range(0, len(text), chunk_size):
                chunk = text[idx : idx + chunk_size]
                line_start = text.count("\n", 0, idx) + 1
                doc_key = f"repo:{rel}#{idx // chunk_size}"
                conn.execute(
                    """
                    INSERT INTO documents(
                        doc_key, origin, source_id, source_type, layer, file_path, abs_path, url,
                        heading, line_start, text, tokenized,
                        soc_versions, soc_family, cann_versions, cann_major,
                        operators, apis, bottlenecks, evidence_level, verification_status, metadata_json
                    ) VALUES(?, 'repo', ?, 'code_file', ?, ?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'tier1_source_only', 'repo_indexed', '{}')
                    ON CONFLICT(doc_key) DO UPDATE SET
                        text=excluded.text, tokenized=excluded.tokenized, updated_at=CURRENT_TIMESTAMP
                    """,
                    (
                        doc_key,
                        f"repo:{repo_path.name}",
                        f"repo:{repo_path.name}",
                        rel,
                        str(p),
                        f"{p.name} (L{line_start})",
                        line_start,
                        chunk,
                        tokenize_for_fts(f"{p.name}\n{chunk}"),
                        json.dumps(meta["soc_versions"], ensure_ascii=False),
                        meta["soc_family"],
                        json.dumps(meta["cann_versions"], ensure_ascii=False),
                        meta["cann_major"],
                        json.dumps(meta["operators"] or ([op] if op else []), ensure_ascii=False),
                        json.dumps(meta["apis"], ensure_ascii=False),
                        json.dumps(meta["bottlenecks"], ensure_ascii=False),
                    ),
                )
        conn.commit()
    finally:
        conn.close()
    return {
        "repo": str(repo_path),
        "files_indexed": total_files,
        "symbols_indexed": total_syms,
        "edges_indexed": total_edges,
    }


def query_code_graph(
    db_path: Path,
    query: str,
    *,
    operator: str | None = None,
    kind: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Query symbols and expand 1-hop dependencies (Host <-> TilingData <-> Kernel <-> APIs)."""
    conn = get_connection(db_path)
    try:
        terms = [t.strip() for t in re.split(r"[\s,;:]+", query) if len(t.strip()) >= 2]
        where = []
        params: list[Any] = []
        if operator:
            where.append("(LOWER(operator) LIKE ? OR LOWER(file_path) LIKE ? OR LOWER(name) LIKE ?)")
            op_like = f"%{operator.lower()}%"
            params.extend([op_like, op_like, op_like])
        if kind:
            where.append("kind = ?")
            params.append(kind)
        if terms:
            or_clauses = []
            for t in terms[:6]:
                tl = f"%{t.lower()}%"
                or_clauses.append("(LOWER(name) LIKE ? OR LOWER(apis_used) LIKE ? OR LOWER(signature) LIKE ? OR LOWER(file_path) LIKE ?)")
                params.extend([tl, tl, tl, tl])
            where.append("(" + " OR ".join(or_clauses) + ")")

        sql = "SELECT * FROM code_symbols"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY CASE kind WHEN 'tiling_func' THEN 1 WHEN 'tiling_struct' THEN 2 WHEN 'kernel_class' THEN 3 WHEN 'kernel_func' THEN 4 ELSE 5 END, id LIMIT ?"
        params.append(limit * 3)

        rows = conn.execute(sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            sym_key = row["symbol_key"]
            out_edges = conn.execute(
                "SELECT dst_symbol, relation FROM code_edges WHERE src_symbol=? LIMIT 20", (sym_key,)
            ).fetchall()
            in_edges = conn.execute(
                "SELECT src_symbol, relation FROM code_edges WHERE dst_symbol=? OR dst_symbol=? LIMIT 12",
                (sym_key, f"symbol::{row['name']}"),
            ).fetchall()

            # Score exact name matches higher
            q_low = query.lower()
            score = 1.0
            if row["name"].lower() == q_low:
                score += 5.0
            elif q_low in row["name"].lower():
                score += 3.0
            for t in terms:
                if t.lower() in row["name"].lower():
                    score += 1.5
                if t.lower() in (row["apis_used"] or "").lower():
                    score += 1.0

            results.append({
                "symbol_key": sym_key,
                "name": row["name"],
                "kind": row["kind"],
                "language": row["language"],
                "operator": row["operator"],
                "file_path": row["file_path"],
                "line_start": row["line_start"],
                "signature": row["signature"],
                "apis_used": json.loads(row["apis_used"] or "[]"),
                "outgoing": [{"target": e["dst_symbol"], "relation": e["relation"]} for e in out_edges],
                "incoming": [{"source": e["src_symbol"], "relation": e["relation"]} for e in in_edges],
                "snippet": row["snippet"][:600],
                "score": round(score, 2),
            })
        results.sort(key=lambda x: (-x["score"], x["file_path"], x["line_start"]))
        return results[:limit]
    finally:
        conn.close()
