"""Unified ingestion pipeline: Local Ascend RAG corpus + hardware baselines + benchmarks + curated cases + error signatures + Code Graph + Vectors."""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .ast_auditor import extract_cpp_ast_symbols
from .code_graph import API_PATTERN, extract_from_markdown, index_repository, upsert_symbols_and_edges
from .config import RAGConfig
from .db import init_db, set_meta, tokenize_for_fts
from .embeddings import NeuralEngine, hash_embed
from .rules import seed_and_distill_causal_rules

KNOWN_OPERATORS = [
    "PadV3Grad", "ConcatD", "ConfusionTransposeD", "CtcLossV2", "LayerNormV3",
    "MultilabelMarginLoss", "PReluGradUpdate", "QuantUpdateScatter",
    "StridedSliceGrad", "SyncBatchNormGatherStats",
    "Matmul", "FlashAttention", "FlashMLA", "SoftMax", "RmsNorm", "LayerNorm",
    "Gather", "Scatter", "Transpose", "ReduceSum", "ReduceMax", "TopK", "ArgMax",
]

SOC_RE = re.compile(r"\b(?:Ascend\s*)?(910B[1-4]?|910C|910A|950DT|950|310P|310B|Atlas\s*900\s*A2)\b", re.IGNORECASE)
CANN_RE = re.compile(r"\bCANN[\s_-]*([0-9]+\.[0-9]+(?:\.[0-9A-Za-z]+)?)\b", re.IGNORECASE)
ERROR_CODE_RE = re.compile(r"\b(E[A-Z]?[0-9]{4,5}|EL[0-9]{4}|EZ[0-9]{4}|EE[0-9]{4}|EI[0-9]{4})\b")

BOTTLENECK_KEYWORDS = {
    "memory_bound": ["memory-bound", "memory bound", "hbm", "带宽", "mte2", "mte3", "搬运", "datacopy"],
    "bank_conflict": ["bank conflict", "bank冲突", "ub冲突", "访存冲突"],
    "scalar_overhead": ["scalar", "标量", "地址计算", "索引计算", "循环开销"],
    "pipeline_bubble": ["double buffer", "双缓冲", "流水", "pipeline", "setflag", "waitflag", "ping-pong", "重叠"],
    "load_imbalance": ["负载不均", "尾块", "tail", "多核划分", "blockdim", "核间"],
    "alignment": ["32b", "256b", "对齐", "alignment", "datacopypad", "非连续"],
    "host_tiling_overhead": ["tiling", "launch", "调度开销", "host", "workspace"],
    "vector_compute": ["vector", "simd", "repeat", "mask", "归约", "reduce"],
    "cube_compute": ["cube", "mmad", "matmul", "l0a", "l0b", "l0c", "fixpipe"],
    "atomic_contention": ["atomicadd", "setatomicadd", "原子加", "写冲突"],
    "precision": ["精度", "fp16", "bf16", "fp32", "nan", "inf", "误差", "atol", "rtol"],
}


def compute_local_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Fast deterministic zero-dependency semantic vector using signed word + char-trigram + CJK-bigram hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec
    low = text.lower()
    feats: list[tuple[str, float]] = []

    # Word / identifier tokens
    for tok in re.findall(r"[a-z0-9_]{2,}", low):
        feats.append((f"w:{tok}", 1.5))
        if len(tok) >= 4:
            for i in range(0, min(len(tok) - 2, 12)):
                feats.append((f"c:{tok[i:i+3]}", 0.5))

    # CJK unigrams & bigrams
    for run in re.findall(r"[\u4e00-\u9fff]+", low):
        for ch in run:
            feats.append((f"z1:{ch}", 0.8))
        for i in range(len(run) - 1):
            feats.append((f"z2:{run[i:i+2]}", 1.6))

    for feat, weight in feats:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def extract_metadata_tags(
    text: str,
    file_path: str,
    *,
    source_type: str = "",
    verification_status: str = "",
    extra_platforms: list[str] | None = None,
) -> dict[str, Any]:
    """Extract hardware SoC, CANN version, operators, AscendC APIs, bottlenecks, and evidence tier."""
    sample = f"{file_path}\n{text[:12000]}"

    # SoC extraction
    socs: set[str] = set()
    for m in SOC_RE.finditer(sample):
        raw = m.group(1).upper().replace(" ", "")
        if raw.startswith("ATLAS900A2"):
            socs.add("Ascend910B")
        else:
            socs.add(f"Ascend{raw}" if not raw.startswith("ASCEND") else raw)
    for p in extra_platforms or []:
        if p:
            socs.add(str(p))

    soc_family = "generic"
    if any("910B" in s for s in socs):
        soc_family = "Ascend910B"
    elif any("910C" in s for s in socs):
        soc_family = "Ascend910C"
    elif any("950" in s for s in socs):
        soc_family = "Ascend950"
    elif any("310" in s for s in socs):
        soc_family = "Ascend310"

    # CANN versions
    canns = sorted({m.group(1) for m in CANN_RE.finditer(sample)})
    if not canns and "cann910" in file_path.lower():
        canns = ["9.1.0"]
    cann_major = canns[0].split(".", 1)[0] if canns else "generic"

    # Operators
    low_sample = sample.lower()
    ops = [op for op in KNOWN_OPERATORS if op.lower() in low_sample]

    # AscendC APIs
    apis = sorted(set(API_PATTERN.findall(text[:20000])))

    # Bottlenecks
    bottlenecks = [
        b for b, kws in BOTTLENECK_KEYWORDS.items() if any(kw in low_sample for kw in kws)
    ]

    # Evidence quality tier (aligned with 算子优化到极限的rag是怎么样的.md)
    ver_low = (verification_status or "").lower()
    fp_low = file_path.lower()
    if "measured" in ver_low or "verified_device" in ver_low or "run_sheet" in fp_low:
        evidence = "tier4_measured_complete"
    elif source_type == "curated_case" or fp_low.startswith(("a-local/", "c-enhanced/", "g-case-library/")):
        evidence = "tier3_measured_partial"
    elif fp_low.startswith(("b-official/", "b2-cann/", "d-best-practices/", "d-official-ops-deep/", "d-anti-regression/", "hardware/")):
        evidence = "tier2_documented"
    elif source_type == "conversation" or fp_low.startswith("e-session-conversations/"):
        evidence = "tier0_unverified"
    else:
        evidence = "tier1_source_only"

    return {
        "soc_versions": sorted(socs),
        "soc_family": soc_family,
        "cann_versions": canns,
        "cann_major": cann_major,
        "operators": ops,
        "apis": apis[:40],
        "bottlenecks": bottlenecks,
        "evidence_level": evidence,
    }


def split_markdown_chunks(path: str, text: str, max_chars: int = 3800) -> Iterator[dict[str, Any]]:
    """Heading-aware Markdown chunker that preserves fenced code blocks."""
    heading: list[tuple[int, str]] = []
    lines: list[str] = []
    fenced: str | None = None
    start = 1
    size = 0

    for number, line in enumerate(text.splitlines(), 1):
        fence = re.match(r"^\s*(`{3,}|~{3,})", line)
        match = re.match(r"^(#{1,6})\s+(.+)", line) if fenced is None else None
        if match or (lines and fenced is None and size + len(line) > max_chars):
            body = "\n".join(lines).strip()
            if body:
                yield {"file": path, "heading": " > ".join(t for _, t in heading), "line": start, "text": body}
            lines = []
            size = 0
        if match:
            level = len(match.group(1))
            heading = [(d, t) for d, t in heading if d < level]
            heading.append((level, match.group(2).strip()))
        else:
            if not lines:
                start = number
                size = 0
            lines.append(line)
            size += len(line) + 1
        if fence:
            ch = fence.group(1)[0]
            if fenced is None:
                fenced = ch
            elif fenced == ch:
                fenced = None
    if lines:
        body = "\n".join(lines).strip()
        if body:
            yield {"file": path, "heading": " > ".join(t for _, t in heading), "line": start, "text": body}


def ingest_all(cfg: RAGConfig, *, rebuild: bool = False) -> dict[str, Any]:
    """Build or update the unified SQLite database from all local sources."""
    t0 = time.time()
    conn = init_db(cfg.db_path)
    stats: dict[str, Any] = {
        "local_files": 0,
        "official_src_files": 0,
        "chunks_indexed": 0,
        "vectors_indexed": 0,
        "vector_model": "",
        "code_symbols": 0,
        "code_edges": 0,
        "curated_cases": 0,
        "error_signatures": 0,
        "historical_experiments": 0,
        "historical_experiment_shapes": 0,
        "hardware_docs": 0,
        "cann_header_truth_entries": 0,
        "causal_rules_seeded": 0,
        "causal_rules_distilled": 0,
        "repos_indexed": [],
    }

    neural = NeuralEngine(cfg)
    # Collect high-signal chunks for batch neural embedding (exclude noisy raw chat/snapshot dumps from dense space)
    pending_embed_ids: list[int] = []
    pending_embed_texts: list[str] = []
    NOISY_LAYERS = {"E-session-conversations", "F-local-evidence"}

    try:
        if rebuild:
            conn.executescript("""
                DELETE FROM documents WHERE origin IN ('local', 'hardware', 'zmd_curated', 'official_src');
                DELETE FROM doc_vectors;
                DELETE FROM code_symbols;
                DELETE FROM code_edges;
                DELETE FROM curated_cases;
                DELETE FROM error_signatures;
                DELETE FROM cann_api_truth;
                DELETE FROM causal_rules;
                DELETE FROM experiments WHERE source_origin IN ('historical_benchmark', 'local_run_sheet');
            """)
            conn.commit()

        local_root = cfg.local_rag_source
        corpus_root = local_root / "corpus"
        data_root = local_root / "data"

        # Load sources manifest
        source_meta: dict[str, dict[str, Any]] = {}
        sources_file = data_root / "sources.jsonl"
        if sources_file.is_file():
            with sources_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    source_meta[rec["corpus_file"]] = rec

        # 1. Ingest local corpus Markdown files
        def _ingest_md_dir(root_dir: Path, origin: str, default_layer: str | None = None) -> tuple[int, int, int, int]:
            files_n = chunks_n = syms_n = edges_n = 0
            if not root_dir.is_dir():
                return 0, 0, 0, 0
            for md_file in sorted(root_dir.rglob("*.md")):
                rel = md_file.relative_to(root_dir).as_posix()
                rel_path = f"{default_layer}/{rel}" if default_layer else rel
                try:
                    text = md_file.read_text(encoding="utf-8-sig", errors="ignore")
                except OSError:
                    continue
                if not text.strip():
                    continue
                files_n += 1
                src = source_meta.get(rel, {})
                layer = default_layer or rel.split("/", 1)[0]
                src_type = src.get("source_type") or ("hardware_baseline" if origin == "hardware" else "markdown_doc")
                ver_status = src.get("verification_status") or ("verified_baseline" if origin == "hardware" else "")
                meta = extract_metadata_tags(text, rel_path, source_type=src_type, verification_status=ver_status)

                if src_type == "curated_case":
                    title, _, body = text.partition("\n")
                    chunks = [{"file": rel_path, "heading": title.removeprefix("# ").strip(), "line": 2, "text": body.strip()}]
                else:
                    chunks = list(split_markdown_chunks(rel_path, text))

                for idx, ch in enumerate(chunks):
                    doc_key = f"{origin}:{rel_path}#{idx}"
                    tokenized = tokenize_for_fts(f"{ch['heading']}\n{ch['text']}")
                    cur = conn.execute(
                        """
                        INSERT INTO documents(
                            doc_key, origin, source_id, source_type, layer, file_path, abs_path, url,
                            heading, line_start, text, tokenized,
                            soc_versions, soc_family, cann_versions, cann_major,
                            operators, apis, bottlenecks, evidence_level, verification_status, metadata_json
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(doc_key) DO UPDATE SET
                            heading=excluded.heading, text=excluded.text, tokenized=excluded.tokenized,
                            soc_versions=excluded.soc_versions, soc_family=excluded.soc_family,
                            cann_versions=excluded.cann_versions, cann_major=excluded.cann_major,
                            operators=excluded.operators, apis=excluded.apis, bottlenecks=excluded.bottlenecks,
                            evidence_level=excluded.evidence_level, updated_at=CURRENT_TIMESTAMP
                        RETURNING id
                        """,
                        (
                            doc_key,
                            origin,
                            src.get("source_id", f"{origin}:{rel_path}"),
                            src_type,
                            layer,
                            rel_path,
                            str(md_file.resolve()),
                            ch["heading"],
                            ch["line"],
                            ch["text"],
                            tokenized,
                            json.dumps(meta["soc_versions"], ensure_ascii=False),
                            meta["soc_family"],
                            json.dumps(meta["cann_versions"], ensure_ascii=False),
                            meta["cann_major"],
                            json.dumps(meta["operators"], ensure_ascii=False),
                            json.dumps(meta["apis"], ensure_ascii=False),
                            json.dumps(meta["bottlenecks"], ensure_ascii=False),
                            meta["evidence_level"],
                            ver_status,
                            json.dumps({"origin": origin, "layer": layer}, ensure_ascii=False),
                        ),
                    )
                    doc_id = cur.fetchone()[0]
                    if layer not in NOISY_LAYERS and (layer != "official_ops_cases" or idx < 8):
                        pending_embed_ids.append(doc_id)
                        pending_embed_texts.append(f"{ch['heading']}\n{ch['text'][:512]}")
                    chunks_n += 1

                # Code Graph extraction from markdown code blocks (skip raw conversation logs to keep graph clean)
                if layer != "E-session-conversations":
                    op_hint = meta["operators"][0] if meta["operators"] else ""
                    syms, edges = extract_from_markdown(text, rel_path, str(md_file.resolve()), op_hint)
                    sc, ec = upsert_symbols_and_edges(conn, syms, edges)
                    syms_n += sc
                    edges_n += ec

            return files_n, chunks_n, syms_n, edges_n

        lf, lc, ls, le = _ingest_md_dir(corpus_root, "local")
        stats["local_files"] += lf
        stats["chunks_indexed"] += lc
        stats["vectors_indexed"] += lc
        stats["code_symbols"] += ls
        stats["code_edges"] += le

        for extra_dir in cfg.extra_corpus_dirs:
            is_zmd = "zmd_curated" in extra_dir.name
            origin_tag = "zmd_curated" if is_zmd else "hardware"
            layer_tag = "zmd_curated" if is_zmd else "hardware"
            hf, hc, hs, he = _ingest_md_dir(extra_dir, origin_tag, default_layer=layer_tag)
            stats["hardware_docs"] += hf
            stats["chunks_indexed"] += hc
            stats["vectors_indexed"] += hc
            stats["code_symbols"] += hs
            stats["code_edges"] += he

        # 1c. Ingest real official AscendC source corpus (`corpus/official_ops_src/`: ops-nn, catlass, CANN-AscendC-optimization-Cases)
        official_src_dir = cfg.project_root / "corpus" / "official_ops_src"
        if official_src_dir.is_dir():
            # Markdown optimization cases in official_ops_src
            of_md, oc_md, os_md, oe_md = _ingest_md_dir(official_src_dir, "official_src", default_layer="official_ops_cases")
            stats["official_src_files"] += of_md
            stats["chunks_indexed"] += oc_md
            stats["code_symbols"] += os_md
            stats["code_edges"] += oe_md

            # Real C++/AscendC kernel & host tiling source files parsed with tree-sitter-cpp AST!
            cpp_exts = {".cpp", ".h", ".hpp"}
            for src_file in sorted(official_src_dir.rglob("*")):
                if not src_file.is_file() or src_file.suffix.lower() not in cpp_exts:
                    continue
                try:
                    code = src_file.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if len(code.strip()) < 60 or len(code) > 260_000:
                    continue
                rel = "official_ops_src/" + src_file.relative_to(official_src_dir).as_posix()
                meta = extract_metadata_tags(code, rel, source_type="code_file", verification_status="official_source")
                op_hint = meta["operators"][0] if meta["operators"] else src_file.parent.parent.name
                syms, edges = extract_cpp_ast_symbols(code, rel, str(src_file.resolve()), op_hint)
                sc, ec = upsert_symbols_and_edges(conn, syms, edges)
                stats["official_src_files"] += 1
                stats["code_symbols"] += sc
                stats["code_edges"] += ec

                # Index focused code chunks for direct retrieval (prioritize op_kernel, op_host, catlass kernel/block, and opt-cases)
                if any(k in rel.lower() for k in ("op_kernel", "op_host", "catlass/gemm", "code/op_", "kernel", "tiling")):
                    for c_idx in range(0, min(len(code), 16000), 4000):
                        chunk_txt = code[c_idx : c_idx + 4000]
                        ln_start = code.count("\n", 0, c_idx) + 1
                        doc_key = f"official_src:{rel}#{c_idx // 4000}"
                        heading = f"{src_file.name} (L{ln_start}) [{op_hint}]"
                        cur = conn.execute(
                            """
                            INSERT INTO documents(
                                doc_key, origin, source_id, source_type, layer, file_path, abs_path, url,
                                heading, line_start, text, tokenized,
                                soc_versions, soc_family, cann_versions, cann_major,
                                operators, apis, bottlenecks, evidence_level, verification_status, metadata_json
                            ) VALUES(?, 'official_src', ?, 'code_file', 'official_ops_src', ?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'tier3_measured_partial', 'official_source', '{}')
                            ON CONFLICT(doc_key) DO UPDATE SET text=excluded.text, tokenized=excluded.tokenized, updated_at=CURRENT_TIMESTAMP
                            RETURNING id
                            """,
                            (
                                doc_key, f"official:{rel}", rel, str(src_file.resolve()),
                                heading, ln_start, chunk_txt, tokenize_for_fts(f"{heading}\n{chunk_txt}"),
                                json.dumps(meta["soc_versions"], ensure_ascii=False), meta["soc_family"],
                                json.dumps(meta["cann_versions"], ensure_ascii=False), meta["cann_major"],
                                json.dumps(meta["operators"] or ([op_hint] if op_hint else []), ensure_ascii=False),
                                json.dumps(meta["apis"], ensure_ascii=False),
                                json.dumps(meta["bottlenecks"], ensure_ascii=False),
                            ),
                        )
                        doc_id = cur.fetchone()[0]
                        # Embed first chunk of each official kernel/tiling file into neural dense space
                        if c_idx == 0:
                            pending_embed_ids.append(doc_id)
                            pending_embed_texts.append(f"{heading}\n{chunk_txt[:1100]}")
                        stats["chunks_indexed"] += 1

        # 1b. Ingest Tier-5 Executable Ground Truth: CANN 9.2.1 headers + Ascend910B4.ini intrinsic dtype map
        truth_json = cfg.cann_api_truth_json
        if truth_json.is_file():
            tdata = json.loads(truth_json.read_text(encoding="utf-8"))
            cann_v = tdata.get("cann_version", cfg.target_cann_version)
            soc_v = tdata.get("soc", cfg.target_soc)
            for idx, a in enumerate(tdata.get("apis", [])):
                sig = a.get("signature", "")
                doc = a.get("doc", "")
                name = a.get("name", "")
                if not name:
                    continue
                tkey = f"api::{name}::{idx}"
                conn.execute(
                    """
                    INSERT INTO cann_api_truth(truth_key, name, kind, cann_version, soc, header_path, line_num, signature, doc, tokenized)
                    VALUES(?, ?, 'api', ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(truth_key) DO UPDATE SET signature=excluded.signature, doc=excluded.doc
                    """,
                    (tkey, name, cann_v, soc_v, a.get("header", ""), a.get("line", 0), sig, doc, tokenize_for_fts(f"{name} {sig} {doc}")),
                )
                stats["cann_header_truth_entries"] += 1
            for idx, s in enumerate(tdata.get("structs", [])):
                name = s.get("name", "")
                defn = s.get("definition", "")
                if not name:
                    continue
                tkey = f"struct::{name}::{idx}"
                conn.execute(
                    """
                    INSERT INTO cann_api_truth(truth_key, name, kind, cann_version, soc, header_path, line_num, signature, doc, tokenized)
                    VALUES(?, ?, 'struct', ?, ?, ?, ?, ?, '', ?)
                    ON CONFLICT(truth_key) DO UPDATE SET signature=excluded.signature
                    """,
                    (tkey, name, cann_v, soc_v, s.get("header", ""), s.get("line", 0), defn, tokenize_for_fts(f"{name} {defn}")),
                )
                stats["cann_header_truth_entries"] += 1
            for idx, e in enumerate(tdata.get("enums", [])):
                name = e.get("name", "")
                vals = e.get("values", "")
                if not name:
                    continue
                tkey = f"enum::{name}::{idx}"
                conn.execute(
                    """
                    INSERT INTO cann_api_truth(truth_key, name, kind, cann_version, soc, header_path, line_num, signature, doc, tokenized)
                    VALUES(?, ?, 'enum', ?, ?, ?, ?, ?, '', ?)
                    ON CONFLICT(truth_key) DO UPDATE SET signature=excluded.signature
                    """,
                    (tkey, name, cann_v, soc_v, e.get("header", ""), e.get("line", 0), vals, tokenize_for_fts(f"{name} {vals}")),
                )
                stats["cann_header_truth_entries"] += 1

        ini_path = cfg.platform_ini_path
        if ini_path.is_file():
            ini_text = ini_path.read_text(encoding="utf-8", errors="ignore")
            section = ""
            for lineno, line in enumerate(ini_text.splitlines(), 1):
                st = line.strip()
                if st.startswith("[") and st.endswith("]"):
                    section = st[1:-1]
                elif "Intrinsic_" in st and "|" in st:
                    _, rhs = st.split("=", 1) if "=" in st else ("", st)
                    iname, dtypes = rhs.split("|", 1)
                    iname = iname.strip()
                    sig = f"[{section}] {iname} supported dtypes on Ascend910B4: {dtypes.strip()}"
                    tkey = f"intrinsic::{section}::{iname}"
                    conn.execute(
                        """
                        INSERT INTO cann_api_truth(truth_key, name, kind, cann_version, soc, header_path, line_num, signature, doc, tokenized)
                        VALUES(?, ?, 'intrinsic_dtype', ?, 'Ascend910B4', 'Ascend910B4.ini', ?, ?, ?, ?)
                        ON CONFLICT(truth_key) DO UPDATE SET signature=excluded.signature
                        """,
                        (tkey, iname, cfg.target_cann_version, lineno, sig, section, tokenize_for_fts(f"{iname} {dtypes} {section}")),
                    )
                    stats["cann_header_truth_entries"] += 1

        # 2. Ingest curated-cases.json
        curated_file = data_root / "curated-cases.json"
        if curated_file.is_file():
            cases = json.loads(curated_file.read_text(encoding="utf-8"))
            for c in cases:
                cid = c.get("id") or hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
                perf = str(c.get("performance") or "")
                ev = "tier4_measured_complete" if ("us" in perf.lower() or "μs" in perf) else "tier3_measured_partial"
                conn.execute(
                    """
                    INSERT INTO curated_cases(
                        case_id, operator, category, title, bottleneck, symptom, cause, solution,
                        validation, status, performance, evidence_level, soc, cann_version, source_files, metadata_json
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(case_id) DO UPDATE SET
                        title=excluded.title, symptom=excluded.symptom, cause=excluded.cause,
                        solution=excluded.solution, validation=excluded.validation, performance=excluded.performance
                    """,
                    (
                        cid,
                        c.get("operator", "general"),
                        c.get("category", ""),
                        c.get("title", ""),
                        c.get("bottleneck", ""),
                        c.get("symptom", ""),
                        c.get("cause", ""),
                        c.get("solution", ""),
                        c.get("validation", ""),
                        c.get("status", ""),
                        perf,
                        ev,
                        c.get("soc", "Ascend910B"),
                        c.get("cann_version", "9.1.0"),
                        json.dumps(c.get("sources", []), ensure_ascii=False),
                        json.dumps(c, ensure_ascii=False),
                    ),
                )
                stats["curated_cases"] += 1

        # 3. Ingest error-signatures.jsonl
        err_file = data_root / "error-signatures.jsonl"
        if err_file.is_file():
            with err_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    sig = rec.get("signature", "")
                    codes = sorted(set(ERROR_CODE_RE.findall(sig)))
                    conn.execute(
                        """
                        INSERT INTO error_signatures(
                            error_id, signature, tokenized, operators, error_codes, status, occurrences_json, resolution
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, '')
                        ON CONFLICT(error_id) DO UPDATE SET
                            signature=excluded.signature, tokenized=excluded.tokenized,
                            operators=excluded.operators, error_codes=excluded.error_codes
                        """,
                        (
                            rec["id"],
                            sig,
                            tokenize_for_fts(sig),
                            json.dumps(rec.get("operators", []), ensure_ascii=False),
                            json.dumps(codes, ensure_ascii=False),
                            rec.get("status", ""),
                            json.dumps(rec.get("occurrences", []), ensure_ascii=False),
                        ),
                    )
                    stats["error_signatures"] += 1

        # 4. Ingest data/benchmarks.jsonl (1,780 rows) -> Structured Experiment Memory DB!
        bench_file = data_root / "benchmarks.jsonl"
        if bench_file.is_file():
            grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
            with bench_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    key = (
                        rec.get("operator", "unknown"),
                        rec.get("experiment", "default"),
                        rec.get("candidate_version", "candidate"),
                    )
                    grouped[key].append(rec)

            for (op, exp_name, cand_ver), rows in grouped.items():
                exp_id = f"hist-{op}-{exp_name}-{cand_ver}"
                base_vals = [r["baseline_us"] for r in rows if r.get("baseline_us") is not None]
                cand_vals = [r["candidate_us"] for r in rows if r.get("candidate_us") is not None]
                spd_vals = [r["speedup"] for r in rows if r.get("speedup") is not None]
                avg_base = round(sum(base_vals) / len(base_vals), 4) if base_vals else None
                avg_cand = round(sum(cand_vals) / len(cand_vals), 4) if cand_vals else None
                avg_spd = round(sum(spd_vals) / len(spd_vals), 4) if spd_vals else None
                status = "success" if (avg_spd and avg_spd > 1.01) else ("failed" if (avg_spd and avg_spd < 0.99) else "historical")

                conn.execute(
                    """
                    INSERT INTO experiments(
                        experiment_id, operator, git_commit, parent_commit, hypothesis, modification,
                        technique, soc, cann_version, shape_summary, correctness,
                        baseline_us, candidate_us, speedup, status, source_origin, notes
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, 'Ascend910B', '9.1.0', ?, 'historical', ?, ?, ?, ?, 'historical_benchmark', ?)
                    ON CONFLICT(experiment_id) DO UPDATE SET
                        baseline_us=excluded.baseline_us, candidate_us=excluded.candidate_us,
                        speedup=excluded.speedup, status=excluded.status
                    """,
                    (
                        exp_id,
                        op,
                        cand_ver,
                        rows[0].get("baseline_version", "baseline"),
                        f"Historical benchmark comparison: {rows[0].get('baseline_version', 'baseline')} -> {cand_ver}",
                        f"{exp_name} ({cand_ver})",
                        json.dumps([cand_ver], ensure_ascii=False),
                        f"{len(rows)} cases",
                        avg_base,
                        avg_cand,
                        avg_spd,
                        status,
                        f"Imported from benchmarks.jsonl ({len(rows)} case measurements, scope={rows[0].get('metric_scope', 'historical')})",
                    ),
                )
                stats["historical_experiments"] += 1

                for r in rows:
                    case_name = str(r.get("case", "0"))
                    conn.execute(
                        """
                        INSERT INTO experiment_shapes(
                            experiment_id, case_name, baseline_us, candidate_us, speedup, correctness, notes
                        ) VALUES(?, ?, ?, ?, ?, 'historical', ?)
                        ON CONFLICT(experiment_id, case_name) DO UPDATE SET
                            baseline_us=excluded.baseline_us, candidate_us=excluded.candidate_us, speedup=excluded.speedup
                        """,
                        (
                            exp_id,
                            case_name,
                            r.get("baseline_us"),
                            r.get("candidate_us"),
                            r.get("speedup"),
                            r.get("source_id", ""),
                        ),
                    )
                    stats["historical_experiment_shapes"] += 1

        # 4b. Also index A-local/operators & A-local/patches run sheets/patch notes into experiments memory
        for sub_dir in ("A-local/operators", "A-local/patches"):
            op_dir = corpus_root / sub_dir
            if not op_dir.is_dir():
                continue
            for md in sorted(op_dir.glob("*.md")):
                try:
                    txt = md.read_text(encoding="utf-8-sig", errors="ignore")
                except OSError:
                    continue
                if len(txt.strip()) < 100:
                    continue
                rel = md.relative_to(corpus_root).as_posix()
                matched_ops = [op for op in KNOWN_OPERATORS if op.lower() in md.name.lower() or op.lower() in txt[:600].lower()]
                if not matched_ops:
                    continue
                op_name = matched_ops[0]
                first_h = next((ln.lstrip("# ").strip() for ln in txt.splitlines() if ln.strip().startswith("#")), md.stem)
                exp_id = f"sheet-{op_name}-{hashlib.md5(rel.encode('utf-8')).hexdigest()[:8]}"
                # Extract representative latency if mentioned (e.g. 12.3us -> 8.1us)
                lats = [float(x) for x in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(?:us|μs)", txt[:4000])]
                b_us = lats[0] if len(lats) >= 2 else None
                c_us = lats[1] if len(lats) >= 2 else (lats[0] if lats else None)
                spd = round(b_us / c_us, 3) if (b_us and c_us and c_us > 0) else None
                conn.execute(
                    """
                    INSERT INTO experiments(
                        experiment_id, operator, hypothesis, modification, technique,
                        soc, cann_version, shape_summary, correctness,
                        baseline_us, candidate_us, speedup, status, source_origin, notes
                    ) VALUES(?, ?, ?, ?, '[]', 'Ascend910B', '9.1.0', ?, 'documented', ?, ?, ?, 'historical', 'local_run_sheet', ?)
                    ON CONFLICT(experiment_id) DO UPDATE SET
                        hypothesis=excluded.hypothesis, modification=excluded.modification, notes=excluded.notes
                    """,
                    (
                        exp_id, op_name, first_h[:200], rel,
                        f"run_sheet:{md.name}", b_us, c_us, spd,
                        f"Source handle: {rel} — read via read_document('{rel}') for full A/B details",
                    ),
                )
                stats["historical_experiments"] += 1

        # 4c. Batch-compute Neural Dense Embeddings (BAAI/bge-small-zh-v1.5 ONNX or API/fallback) for all high-signal chunks!
        if pending_embed_ids:
            # Deduplicate doc_ids preserving latest text
            dedup_map = dict(zip(pending_embed_ids, pending_embed_texts))
            ids_list = list(dedup_map.keys())
            texts_list = list(dedup_map.values())
            vecs, model_id = neural.embed_texts(texts_list, batch_size=64)
            dim = int(vecs.shape[1]) if vecs.ndim == 2 and vecs.shape[0] > 0 else cfg.vector_dim
            conn.executemany(
                "INSERT INTO doc_vectors(doc_id, dim, model, vec) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(doc_id) DO UPDATE SET dim=excluded.dim, model=excluded.model, vec=excluded.vec",
                [(doc_id, dim, model_id, vecs[i].astype(np.float32).tobytes()) for i, doc_id in enumerate(ids_list)],
            )
            stats["vectors_indexed"] = len(ids_list)
            stats["vector_model"] = model_id

        conn.commit()
    finally:
        conn.close()

    # 4b. Seed silicon-physics Causal Rule Cards + auto-distill from curated cases & high-signal docs
    rule_stats = seed_and_distill_causal_rules(cfg)
    stats["causal_rules_seeded"] = rule_stats["seeded_rules"]
    stats["causal_rules_distilled"] = rule_stats["distilled_rules"]

    # 5. Optional configured code repos
    for repo in cfg.code_repos:
        if repo.exists():
            stats["repos_indexed"].append(index_repository(cfg.db_path, repo))

    stats["elapsed_sec"] = round(time.time() - t0, 2)
    conn2 = init_db(cfg.db_path)
    try:
        set_meta(conn2, "last_ingest_stats", stats)
    finally:
        conn2.close()

    return stats
