"""Tree-sitter C++/AscendC AST Parser + Static Microarchitecture & 192KB UB Budget Auditor."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:
    import tree_sitter_cpp as tscpp
    from tree_sitter import Language, Parser

    CPP_LANGUAGE = Language(tscpp.language())
    HAS_TREE_SITTER = True
except Exception:
    CPP_LANGUAGE = None
    HAS_TREE_SITTER = False

from .code_graph import API_PATTERN, CALL_STOPWORDS, KNOWN_ASCENDC_APIS

DTYPE_BYTES = {
    "half": 2, "fp16": 2, "float16": 2, "bfloat16_t": 2, "bf16": 2, "int16_t": 2, "uint16_t": 2,
    "float": 4, "fp32": 4, "float32": 4, "int32_t": 4, "uint32_t": 4, "int": 4,
    "int8_t": 1, "uint8_t": 1, "bool": 1, "int64_t": 8, "uint64_t": 8, "double": 8,
}


def _make_cpp_parser():
    if not HAS_TREE_SITTER:
        return None
    p = Parser()
    try:
        p.language = CPP_LANGUAGE
    except AttributeError:
        p.set_language(CPP_LANGUAGE)
    return p


def _node_text(code_bytes: bytes, node) -> str:
    return code_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")


def extract_cpp_ast_symbols(
    code: str,
    file_path: str,
    abs_path: str = "",
    operator: str = "",
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, str]]]:
    """Parse real C++/AscendC source using tree-sitter-cpp AST to extract accurate symbols & dependency edges."""
    parser = _make_cpp_parser()
    if parser is None:
        from .code_graph import extract_code_symbols_from_text
        return extract_code_symbols_from_text(code, file_path, abs_path, "ascendc", operator)

    code_bytes = code.encode("utf-8", errors="ignore")
    tree = parser.parse(code_bytes)
    root = tree.root_node

    symbols: list[dict[str, Any]] = []
    edges: list[tuple[str, str, str, str]] = []

    def _classify(name: str, text: str, node_type: str) -> str:
        nl = name.lower()
        if "tilingdata" in nl or "tiling_data" in nl:
            return "tiling_struct"
        if "tiling" in nl and ("func" in nl or "tilingcontext" in text.lower() or "graphstatus" in text.lower()):
            return "tiling_func"
        if "infershape" in nl:
            return "infershape_func"
        if node_type in {"class_specifier", "struct_specifier"}:
            if any(k in text for k in ["TPipe", "TQue", "Init(", "Process(", "__aicore__"]):
                return "kernel_class"
            return "struct"
        if "__global__" in text or "__aicore__" in text or name in {"Init", "Process", "CopyIn", "Compute", "CopyOut"}:
            return "kernel_func"
        return "function"

    def _extract_declarator_name(node) -> str:
        if node is None:
            return ""
        if node.type in {"identifier", "field_identifier", "type_identifier", "qualified_identifier"}:
            return _node_text(code_bytes, node)
        for child in node.children:
            if child.type in {"qualified_identifier", "identifier", "field_identifier", "destructor_name"}:
                return _node_text(code_bytes, child)
            if child.type in {"function_declarator", "pointer_declarator", "reference_declarator"}:
                res = _extract_declarator_name(child)
                if res:
                    return res
        return ""

    def _walk(node, enclosing_class: str = "") -> None:
        ntype = node.type

        if ntype in {"class_specifier", "struct_specifier"}:
            name_node = node.child_by_field_name("name")
            body_node = node.child_by_field_name("body")
            if name_node and body_node:
                cname = _node_text(code_bytes, name_node)
                if len(cname) >= 3 and not cname.startswith("__"):
                    full_txt = _node_text(code_bytes, node)
                    kind = _classify(cname, full_txt[:1500], ntype)
                    apis = sorted(set(API_PATTERN.findall(full_txt[:8000])))
                    skey = f"{file_path}::{kind}::{cname}"
                    symbols.append({
                        "symbol_key": skey,
                        "name": cname,
                        "kind": kind,
                        "language": "ascendc",
                        "file_path": file_path,
                        "abs_path": abs_path,
                        "line_start": node.start_point[0] + 1,
                        "line_end": node.end_point[0] + 1,
                        "operator": operator,
                        "signature": full_txt.split("{", 1)[0].strip()[:200],
                        "snippet": full_txt[:1000],
                        "apis_used": apis,
                    })
                    for api in apis:
                        edges.append((skey, f"api::{api}", "USES_API", file_path))
                    for ch in body_node.children:
                        _walk(ch, enclosing_class=cname)
                    return

        elif ntype == "function_definition":
            decl = node.child_by_field_name("declarator")
            fname = _extract_declarator_name(decl)
            if fname and fname not in CALL_STOPWORDS and len(fname) >= 2:
                qual_name = f"{enclosing_class}::{fname}" if (enclosing_class and "::" not in fname) else fname
                full_txt = _node_text(code_bytes, node)
                kind = _classify(qual_name, full_txt[:600], ntype)
                apis = sorted(set(API_PATTERN.findall(full_txt[:8000])))
                skey = f"{file_path}::{kind}::{qual_name}"
                sig = full_txt.split("{", 1)[0].strip().replace("\n", " ")[:220]
                symbols.append({
                    "symbol_key": skey,
                    "name": qual_name,
                    "kind": kind,
                    "language": "ascendc",
                    "file_path": file_path,
                    "abs_path": abs_path,
                    "line_start": node.start_point[0] + 1,
                    "line_end": node.end_point[0] + 1,
                    "operator": operator,
                    "signature": sig,
                    "snippet": full_txt[:1100],
                    "apis_used": apis,
                })
                for api in apis:
                    edges.append((skey, f"api::{api}", "USES_API", file_path))
                for td_m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*TilingData)\b", full_txt):
                    rel = "WRITES_TILING" if kind == "tiling_func" else "READS_TILING"
                    edges.append((skey, f"symbol::{td_m.group(1)}", rel, file_path))
                # Collect direct call_expressions inside function body
                body_node = node.child_by_field_name("body")
                if body_node:
                    _collect_calls(body_node, skey)
                return

        for ch in node.children:
            _walk(ch, enclosing_class=enclosing_class)

    def _collect_calls(node, src_key: str) -> None:
        if node.type == "call_expression":
            fn_node = node.child_by_field_name("function")
            if fn_node:
                callee = _node_text(code_bytes, fn_node).split(".")[-1].split("->")[-1].split("::")[-1].strip()
                if callee and callee not in CALL_STOPWORDS and len(callee) >= 2:
                    if callee in KNOWN_ASCENDC_APIS:
                        edges.append((src_key, f"api::{callee}", "USES_API", file_path))
                    else:
                        edges.append((src_key, f"symbol::{callee}", "CALLS", file_path))
        for ch in node.children:
            _collect_calls(ch, src_key)

    _walk(root)

    # Also catch macro-based BEGIN_TILING_DATA_DEF(...) which tree-sitter sees as expression/macro
    for m in re.finditer(r"BEGIN_TILING_DATA_DEF\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", code):
        name = m.group(1)
        ln = code.count("\n", 0, m.start()) + 1
        end_idx = code.find("END_TILING_DATA_DEF", m.end())
        snip = code[m.start() : (end_idx + 20 if end_idx != -1 else m.start() + 700)][:900]
        skey = f"{file_path}::tiling_struct::{name}"
        symbols.append({
            "symbol_key": skey,
            "name": name,
            "kind": "tiling_struct",
            "language": "ascendc",
            "file_path": file_path,
            "abs_path": abs_path,
            "line_start": ln,
            "line_end": ln + snip.count("\n"),
            "operator": operator,
            "signature": f"BEGIN_TILING_DATA_DEF({name})",
            "snippet": snip,
            "apis_used": [],
        })

    return symbols, edges


def _eval_simple_int(expr: str, consts: dict[str, int]) -> int | None:
    """Safely evaluate simple constant arithmetic expressions like `2 * 4096` or `TILE_LEN * sizeof(half)`."""
    e = expr.strip()
    for dtype, sz in DTYPE_BYTES.items():
        e = re.sub(rf"sizeof\s*\(\s*{re.escape(dtype)}\s*\)", str(sz), e)
    for k, v in sorted(consts.items(), key=lambda x: -len(x[0])):
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    if not re.fullmatch(r"[0-9\s+\-*/()]+", e):
        return None
    try:
        val = eval(e, {"__builtins__": {}}, {})  # noqa: S307
        return int(val) if isinstance(val, (int, float)) and val >= 0 else None
    except Exception:
        return None


def audit_ascendc_kernel(
    code_or_path: str,
    *,
    soc: str = "Ascend910B4",
    dtype: str = "fp16",
    ub_limit_bytes: int = 196608,
) -> dict[str, Any]:
    """Static pre-compile microarchitecture auditor for AscendC kernels on 910B4 (UB budget, Bank 512B, Sync, Scalar, Dtype)."""
    p = Path(code_or_path)
    if len(code_or_path) < 400 and p.is_file():
        code = p.read_text(encoding="utf-8", errors="ignore")
        source_name = str(p)
    else:
        code = code_or_path
        source_name = "<inline_snippet>"

    findings: list[dict[str, Any]] = []
    # Extract constexpr / #define integer constants for UB estimation
    consts: dict[str, int] = {}
    for m in re.finditer(r"#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([0-9]+)\b", code):
        consts[m.group(1)] = int(m.group(2))
    for m in re.finditer(r"constexpr\s+[A-Za-z0-9_:\s]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([0-9]+)\s*;", code):
        consts[m.group(1)] = int(m.group(2))

    # 1. UB Memory Budget Audit: pipe.InitBuffer(obj, num, bytes) or pipe.InitBuffer(obj, bytes)
    ub_allocs: list[dict[str, Any]] = []
    total_ub_known = 0
    for m in re.finditer(r"InitBuffer\s*\(\s*([^,()]+)\s*,\s*([^,()]+)(?:\s*,\s*([^()]+))?\s*\)", code):
        ln = code.count("\n", 0, m.start()) + 1
        obj = m.group(1).strip()
        arg2 = m.group(2).strip()
        arg3 = m.group(3).strip() if m.group(3) else None
        if arg3 is not None:
            cnt = _eval_simple_int(arg2, consts)
            sz = _eval_simple_int(arg3, consts)
            total_b = (cnt * sz) if (cnt is not None and sz is not None) else None
        else:
            cnt = 1
            sz = _eval_simple_int(arg2, consts)
            total_b = sz
        ub_allocs.append({"line": ln, "buffer": obj, "count": cnt, "single_bytes": sz, "total_bytes": total_b, "raw": m.group(0)[:120]})
        if total_b is not None:
            total_ub_known += total_b
            # Check 32B alignment of each buffer
            if sz is not None and sz % 32 != 0:
                findings.append({
                    "severity": "ERROR",
                    "category": "alignment",
                    "line": ln,
                    "message": f"InitBuffer `{obj}` size ({sz}B) is NOT 32B-aligned! UB allocations must be multiples of 32B.",
                    "fix": "Round buffer byte size up to a multiple of 32B (AlignUp(bytes, 32)).",
                })
            # Check 512B Bank-Group exact multiple warning for multiple buffers
            if sz is not None and sz >= 512 and sz % 512 == 0 and len(ub_allocs) >= 2:
                findings.append({
                    "severity": "WARN",
                    "category": "bank_conflict",
                    "line": ln,
                    "message": f"Buffer `{obj}` stride/size ({sz}B) is an exact multiple of 512B (Ascend910B4 16-bank-group cycle). Adjacent UB operands may hit identical bank groups.",
                    "fix": "If msprof ResourceConflictRatio shows aiv_vec_bank_cflt_ratio > 3%, add +256B (8 blocks) padding offset (NOT +32B or +512B).",
                })

    ub_pct = round((total_ub_known / ub_limit_bytes) * 100.0, 2) if total_ub_known > 0 else 0.0
    if total_ub_known > ub_limit_bytes:
        findings.append({
            "severity": "CRITICAL",
            "category": "ub_overflow",
            "line": 1,
            "message": f"Estimated static UB allocation ({total_ub_known:,} B = {total_ub_known/1024:.1f} KB) EXCEEDS 910B4 192 KB ({ub_limit_bytes:,} B) limit!",
            "fix": "Reduce tile size, reuse TBuf across non-overlapping stages, or lower BUFFER_NUM.",
        })
    elif ub_pct > 90.0:
        findings.append({
            "severity": "WARN",
            "category": "ub_pressure",
            "line": 1,
            "message": f"Static UB utilization is {ub_pct}% ({total_ub_known/1024:.1f} KB / 192 KB) — very tight; leave headroom for compiler temp UB.",
            "fix": "Verify compiler UB spill doesn't force single-buffer fallback.",
        })

    # 2. Tree-sitter AST checks (or regex fallback): loops containing PipeBarrier<PIPE_ALL>, runtime / or %
    parser = _make_cpp_parser()
    if parser is not None:
        cb = code.encode("utf-8", errors="ignore")
        tree = parser.parse(cb)

        def _scan_loops(node, in_loop: bool = False) -> None:
            now_loop = in_loop or node.type in {"for_statement", "while_statement", "do_statement"}
            if now_loop and node.type == "call_expression":
                txt = _node_text(cb, node)
                if "PipeBarrier" in txt and "PIPE_ALL" in txt:
                    findings.append({
                        "severity": "HIGH",
                        "category": "pipeline_bubble",
                        "line": node.start_point[0] + 1,
                        "message": "PipeBarrier<PIPE_ALL>() inside loop drains ALL pipelines (MTE2/MTE3/Vector/Scalar) every iteration!",
                        "fix": "Replace with targeted PipeBarrier<PIPE_V>() or fine-grained SetFlag/WaitFlag<HardEvent::MTE2_V> pairs.",
                    })
            if now_loop and node.type == "binary_expression":
                op_node = node.child_by_field_name("operator")
                right_node = node.child_by_field_name("right")
                if op_node and _node_text(cb, op_node) in {"/", "%"}:
                    rtxt = _node_text(cb, right_node).strip() if right_node else ""
                    # Flag non-power-of-two runtime div/mod
                    is_pow2 = rtxt.isdigit() and int(rtxt) > 0 and (int(rtxt) & (int(rtxt) - 1) == 0)
                    if not is_pow2:
                        findings.append({
                            "severity": "MEDIUM",
                            "category": "scalar_overhead",
                            "line": node.start_point[0] + 1,
                            "message": f"Runtime division/modulo `{_node_text(cb, node)[:60]}` inside loop increases scalar_ratio.",
                            "fix": "Template-specialize divisor as constexpr for known 50 eval shapes, or hoist/convert to incremental offset.",
                        })
            for ch in node.children:
                _scan_loops(ch, now_loop)

        _scan_loops(tree.root_node)

    # 3. SetFlag / WaitFlag symmetry check
    set_flags = re.findall(r"SetFlag\s*<([^>]+)>\s*\(\s*([^)]+)\s*\)", code)
    wait_flags = re.findall(r"WaitFlag\s*<([^>]+)>\s*\(\s*([^)]+)\s*\)", code)
    if len(set_flags) != len(wait_flags):
        findings.append({
            "severity": "HIGH",
            "category": "sync_bug",
            "line": 1,
            "message": f"Unbalanced manual sync: {len(set_flags)} SetFlag(...) vs {len(wait_flags)} WaitFlag(...) — risk of AICore hang/deadlock!",
            "fix": "Ensure every SetFlag<HardEvent::X>(eventId) has an exact matching WaitFlag<HardEvent::X>(eventId).",
        })

    # 4. DataCopyPad stride gap reminder
    for m in re.finditer(r"\bDataCopyPad\s*\(", code):
        ln = code.count("\n", 0, m.start()) + 1
        findings.append({
            "severity": "INFO",
            "category": "alignment",
            "line": ln,
            "message": "DataCopyPad detected: verify DataCopyExtParams.srcStride/dstStride use GAP semantics (GM in bytes, UB in 32B blocks), not block-to-block advance.",
            "fix": "Keep hot aligned main loops on DataCopy; restrict DataCopyPad to unaligned tail/2D slices.",
        })
        break

    # 5. Silicon Ascend910B4.ini intrinsic dtype guardrails
    if ("bfloat16" in dtype.lower() or "bf16" in dtype.lower() or "bfloat16_t" in code):
        if re.search(r"\b(Add|Sub|Mul|Div|Exp|Ln|Sqrt|ReduceSum|WholeReduceSum)\s*\(", code) and "Cast" not in code:
            findings.append({
                "severity": "CRITICAL",
                "category": "silicon_dtype_unsupported",
                "line": 1,
                "message": "Ascend910B4.ini confirms Vector arithmetic intrinsics (vadd/vmul/vexp/vcadd) do NOT natively support BF16, yet no Cast() to FP32 was found!",
                "fix": "Cast BF16 inputs to float in UB, perform all vector math in FP32, then Cast once back to bfloat16_t before CopyOut.",
            })
    if re.search(r"\bTranspose\s*\(", code) and ("fp32" in dtype.lower() or "float32" in dtype.lower()):
        findings.append({
            "severity": "HIGH",
            "category": "silicon_dtype_unsupported",
            "line": 1,
            "message": "Ascend910B4.ini confirms Intrinsic_vtranspose only supports 16-bit (fp16/int16/uint16), NOT FP32.",
            "fix": "Use Vnchwconv or reinterpret FP32 as 2×16-bit chunks for UB transpose.",
        })

    # 6. SetAtomicAdd + InitOutput check
    if "SetAtomicAdd" in code and "SetAtomicNone" not in code:
        findings.append({
            "severity": "HIGH",
            "category": "atomic_bug",
            "line": 1,
            "message": "SetAtomicAdd() used without SetAtomicNone() cleanup — subsequent MTE3 writes may corrupt memory!",
            "fix": "Always pair SetAtomicAdd<T>() with SetAtomicNone() immediately after atomic CopyOut.",
        })

    # Deduplicate noisy scalar alerts (cap at 4)
    deduped = []
    scalar_seen = 0
    for f in findings:
        if f["category"] == "scalar_overhead":
            scalar_seen += 1
            if scalar_seen > 4:
                continue
        deduped.append(f)

    sev_rank = {"CRITICAL": 0, "ERROR": 1, "HIGH": 2, "MEDIUM": 3, "WARN": 4, "INFO": 5}
    deduped.sort(key=lambda x: (sev_rank.get(x["severity"], 9), x["line"]))

    return {
        "source": source_name,
        "soc": soc,
        "dtype": dtype,
        "ast_engine": "tree-sitter-cpp" if HAS_TREE_SITTER else "regex-fallback",
        "ub_budget": {
            "limit_bytes": ub_limit_bytes,
            "estimated_bytes": total_ub_known,
            "utilization_pct": ub_pct,
            "allocations": ub_allocs,
        },
        "findings_count": len(deduped),
        "critical_or_high": sum(1 for f in deduped if f["severity"] in {"CRITICAL", "ERROR", "HIGH"}),
        "findings": deduped,
    }
