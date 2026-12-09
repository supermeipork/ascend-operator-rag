"""Unified SQLite + FTS5 + Vector + Code Graph + Experiment + msprof Database."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

IDENTIFIER_RE = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*")
CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|[0-9]+")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_for_fts(text: str) -> str:
    """Produce a space-separated token stream supporting C++ identifiers, CamelCase, snake_case, and CJK bigrams."""
    if not text:
        return ""
    tokens: list[str] = []
    for word in IDENTIFIER_RE.findall(text):
        w = word.rstrip(".-")
        if not w:
            continue
        wl = w.lower()
        tokens.append(wl)
        # Split snake_case / dot / dash
        for part in re.split(r"[_.-]+", w):
            if len(part) > 1:
                pl = part.lower()
                if pl != wl:
                    tokens.append(pl)
                # Split CamelCase (e.g., DataCopyPad -> data copy pad)
                camel_parts = CAMEL_RE.findall(part)
                if len(camel_parts) > 1:
                    for cp in camel_parts:
                        cpl = cp.lower()
                        if len(cpl) > 1 and cpl != pl:
                            tokens.append(cpl)
    for run in CJK_RUN_RE.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            for ch in run:
                tokens.append(ch)
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
            if len(run) >= 3:
                for i in range(len(run) - 2):
                    tokens.append(run[i : i + 3])
    return " ".join(tokens)


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

-- 1. Unified document chunks (local corpus + cached ZMD Wiki cards + extra hardware docs)
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_key TEXT UNIQUE NOT NULL,       -- e.g. local:A-local/...#0 or zmd:cannbot/...#0
    origin TEXT NOT NULL,               -- local | zmd | hardware | repo
    source_id TEXT DEFAULT '',
    source_type TEXT DEFAULT '',        -- baseline_document, curated_case, conversation, error_index, zmd_card, code_file, etc.
    layer TEXT DEFAULT '',              -- A-local, B-official, B2-cann, ..., zmd:<source>, hardware
    file_path TEXT NOT NULL,            -- corpus-relative path or zmd card path
    abs_path TEXT DEFAULT '',           -- absolute file path on disk (for local files)
    url TEXT DEFAULT '',                -- web URL (for zmd cards / github)
    heading TEXT DEFAULT '',
    line_start INTEGER DEFAULT 1,
    text TEXT NOT NULL,
    tokenized TEXT NOT NULL,
    soc_versions TEXT DEFAULT '[]',     -- JSON list e.g. ["Ascend910B4", "Ascend910B"]
    soc_family TEXT DEFAULT '',         -- Ascend910B | Ascend910C | Ascend950 | generic
    cann_versions TEXT DEFAULT '[]',    -- JSON list e.g. ["9.1.0"]
    cann_major TEXT DEFAULT '',         -- 9 | 8 | generic
    operators TEXT DEFAULT '[]',        -- JSON list of operator names
    apis TEXT DEFAULT '[]',             -- JSON list of AscendC/CANN APIs mentioned
    bottlenecks TEXT DEFAULT '[]',      -- JSON list of bottleneck tags
    evidence_level TEXT DEFAULT 'tier2_documented', -- tier4_measured_complete, tier3_measured_partial, tier2_documented, tier1_source_only, tier0_unverified
    verification_status TEXT DEFAULT '',
    metadata_json TEXT DEFAULT '{}',
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_docs_origin ON documents(origin);
CREATE INDEX IF NOT EXISTS idx_docs_layer ON documents(layer);
CREATE INDEX IF NOT EXISTS idx_docs_file ON documents(file_path);
CREATE INDEX IF NOT EXISTS idx_docs_soc_family ON documents(soc_family);
CREATE INDEX IF NOT EXISTS idx_docs_cann_major ON documents(cann_major);
CREATE INDEX IF NOT EXISTS idx_docs_evidence ON documents(evidence_level);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    heading,
    tokenized,
    operators,
    apis,
    content='documents',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 0'
);

CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
    INSERT INTO documents_fts(rowid, heading, tokenized, operators, apis)
    VALUES (new.id, new.heading, new.tokenized, new.operators, new.apis);
END;

CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
    INSERT INTO documents_fts(documents_fts, rowid, heading, tokenized, operators, apis)
    VALUES('delete', old.id, old.heading, old.tokenized, old.operators, old.apis);
END;

CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents BEGIN
    INSERT INTO documents_fts(documents_fts, rowid, heading, tokenized, operators, apis)
    VALUES('delete', old.id, old.heading, old.tokenized, old.operators, old.apis);
    INSERT INTO documents_fts(rowid, heading, tokenized, operators, apis)
    VALUES (new.id, new.heading, new.tokenized, new.operators, new.apis);
END;

-- 2. Dense semantic vectors (float32 blobs, works with local numpy projection or external embedding API)
CREATE TABLE IF NOT EXISTS doc_vectors (
    doc_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    dim INTEGER NOT NULL,
    model TEXT NOT NULL,
    vec BLOB NOT NULL
);

-- 3. Code Knowledge Graph (Host Tiling <-> TilingData <-> Kernel <-> AscendC APIs)
CREATE TABLE IF NOT EXISTS code_symbols (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol_key TEXT UNIQUE NOT NULL,    -- file_path::kind::name
    name TEXT NOT NULL,
    kind TEXT NOT NULL,                 -- tiling_func | tiling_struct | kernel_class | kernel_func | function | struct | macro | api
    language TEXT DEFAULT 'ascendc',
    file_path TEXT NOT NULL,
    abs_path TEXT DEFAULT '',
    line_start INTEGER DEFAULT 1,
    line_end INTEGER DEFAULT 1,
    operator TEXT DEFAULT '',
    signature TEXT DEFAULT '',
    snippet TEXT DEFAULT '',
    apis_used TEXT DEFAULT '[]',
    metadata_json TEXT DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_sym_name ON code_symbols(name);
CREATE INDEX IF NOT EXISTS idx_sym_kind ON code_symbols(kind);
CREATE INDEX IF NOT EXISTS idx_sym_op ON code_symbols(operator);

CREATE TABLE IF NOT EXISTS code_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_symbol TEXT NOT NULL,
    dst_symbol TEXT NOT NULL,
    relation TEXT NOT NULL,             -- CALLS | USES_API | READS_TILING | WRITES_TILING | LAUNCHES | DEFINED_IN
    file_path TEXT DEFAULT '',
    UNIQUE(src_symbol, dst_symbol, relation)
);

CREATE INDEX IF NOT EXISTS idx_edge_src ON code_edges(src_symbol);
CREATE INDEX IF NOT EXISTS idx_edge_dst ON code_edges(dst_symbol);

-- 4. Curated Operator Cases (structured problem-solution-evidence cards)
CREATE TABLE IF NOT EXISTS curated_cases (
    case_id TEXT PRIMARY KEY,
    operator TEXT NOT NULL,
    category TEXT DEFAULT '',
    title TEXT NOT NULL,
    bottleneck TEXT DEFAULT '',
    symptom TEXT DEFAULT '',
    cause TEXT DEFAULT '',
    solution TEXT DEFAULT '',
    validation TEXT DEFAULT '',
    status TEXT DEFAULT '',
    performance TEXT DEFAULT '',
    evidence_level TEXT DEFAULT 'tier2_documented',
    soc TEXT DEFAULT '',
    cann_version TEXT DEFAULT '',
    source_files TEXT DEFAULT '[]',
    metadata_json TEXT DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_cases_op ON curated_cases(operator);

-- 5. Error Signatures (compile/runtime/EZxxxx/AICore error index)
CREATE TABLE IF NOT EXISTS error_signatures (
    error_id TEXT PRIMARY KEY,
    signature TEXT NOT NULL,
    tokenized TEXT NOT NULL,
    operators TEXT DEFAULT '[]',
    error_codes TEXT DEFAULT '[]',
    status TEXT DEFAULT '',
    occurrences_json TEXT DEFAULT '[]',
    resolution TEXT DEFAULT ''
);

CREATE VIRTUAL TABLE IF NOT EXISTS error_signatures_fts USING fts5(
    signature,
    tokenized,
    error_codes,
    resolution,
    content='error_signatures',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS errors_ai AFTER INSERT ON error_signatures BEGIN
    INSERT INTO error_signatures_fts(rowid, signature, tokenized, error_codes, resolution)
    VALUES (new.rowid, new.signature, new.tokenized, new.error_codes, new.resolution);
END;

CREATE TRIGGER IF NOT EXISTS errors_ad AFTER DELETE ON error_signatures BEGIN
    INSERT INTO error_signatures_fts(error_signatures_fts, rowid, signature, tokenized, error_codes, resolution)
    VALUES('delete', old.rowid, old.signature, old.tokenized, old.error_codes, old.resolution);
END;

-- 6. Structured Experiment Memory DB (the #1 differentiator per spec!)
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    operator TEXT NOT NULL,
    git_commit TEXT DEFAULT '',
    parent_commit TEXT DEFAULT '',
    git_diff TEXT DEFAULT '',
    hypothesis TEXT DEFAULT '',
    modification TEXT DEFAULT '',
    technique TEXT DEFAULT '[]',        -- JSON list of optimization techniques
    soc TEXT DEFAULT 'Ascend910B4',
    cann_version TEXT DEFAULT '9.1.0',
    dtype TEXT DEFAULT '',
    shape_summary TEXT DEFAULT '',
    correctness TEXT DEFAULT 'unknown', -- pass | fail | partial | unknown
    baseline_us REAL,
    candidate_us REAL,
    speedup REAL,
    status TEXT DEFAULT 'recorded',     -- success | failed | rolled_back | baseline | pending | historical
    failure_reason TEXT DEFAULT '',
    bottleneck TEXT DEFAULT '',
    profiling_json TEXT DEFAULT '{}',
    source_origin TEXT DEFAULT 'live',  -- live | historical_benchmark
    notes TEXT DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_exp_op ON experiments(operator);
CREATE INDEX IF NOT EXISTS idx_exp_status ON experiments(status);
CREATE INDEX IF NOT EXISTS idx_exp_soc ON experiments(soc);
CREATE INDEX IF NOT EXISTS idx_exp_commit ON experiments(git_commit);

CREATE TABLE IF NOT EXISTS experiment_shapes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    case_name TEXT NOT NULL,            -- e.g. case_00..case_49 or DH1..DH5
    shape TEXT DEFAULT '',
    dtype TEXT DEFAULT '',
    baseline_us REAL,
    candidate_us REAL,
    speedup REAL,
    roofline_min_us REAL,
    roofline_efficiency_pct REAL,
    correctness TEXT DEFAULT 'unknown',
    bottleneck TEXT DEFAULT '',
    notes TEXT DEFAULT '',
    UNIQUE(experiment_id, case_name)
);

CREATE INDEX IF NOT EXISTS idx_expshape_case ON experiment_shapes(case_name);
CREATE INDEX IF NOT EXISTS idx_expshape_exp ON experiment_shapes(experiment_id);

-- 7. msprof Performance Profiles
CREATE TABLE IF NOT EXISTS msprof_reports (
    report_id TEXT PRIMARY KEY,
    experiment_id TEXT DEFAULT '',
    operator TEXT NOT NULL,
    case_name TEXT DEFAULT '',
    soc TEXT DEFAULT 'Ascend910B4',
    cann_version TEXT DEFAULT '9.1.0',
    actual_us REAL,
    roofline_min_us REAL,
    efficiency_pct REAL,
    primary_bottleneck TEXT DEFAULT '',
    metrics_json TEXT DEFAULT '{}',
    diagnosis_json TEXT DEFAULT '{}',
    raw_path TEXT DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_msprof_op ON msprof_reports(operator);

-- 8. ZMD Wiki Read-Through Cache (30+ KBs, 35,156+ cards)
CREATE TABLE IF NOT EXISTS zmd_search_cache (
    cache_key TEXT PRIMARY KEY,
    response_json TEXT NOT NULL,
    fetched_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS zmd_card_cache (
    card_path TEXT PRIMARY KEY,
    source TEXT DEFAULT '',
    title TEXT DEFAULT '',
    card_type TEXT DEFAULT '',
    status TEXT DEFAULT '',
    platforms_json TEXT DEFAULT '[]',
    tags_json TEXT DEFAULT '[]',
    frontmatter_json TEXT DEFAULT '{}',
    body TEXT NOT NULL,
    content_url TEXT DEFAULT '',
    fetched_at REAL NOT NULL
);

-- 9. Tier-5 Executable Ground Truth: CANN C++ Headers & Platform Intrinsic Dtype Map
CREATE TABLE IF NOT EXISTS cann_api_truth (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    truth_key TEXT UNIQUE NOT NULL,     -- e.g. api::DataCopy::0 or struct::DataCopyExtParams or intrinsic::Intrinsic_vadd
    name TEXT NOT NULL,
    kind TEXT NOT NULL,                 -- api | struct | enum | intrinsic_dtype
    cann_version TEXT NOT NULL,
    soc TEXT NOT NULL,
    header_path TEXT DEFAULT '',
    line_num INTEGER DEFAULT 0,
    signature TEXT NOT NULL,
    doc TEXT DEFAULT '',
    tokenized TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_truth_name ON cann_api_truth(LOWER(name));
CREATE INDEX IF NOT EXISTS idx_truth_kind ON cann_api_truth(kind);

CREATE VIRTUAL TABLE IF NOT EXISTS cann_api_truth_fts USING fts5(
    name,
    signature,
    tokenized,
    content='cann_api_truth',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 0'
);

CREATE TRIGGER IF NOT EXISTS truth_ai AFTER INSERT ON cann_api_truth BEGIN
    INSERT INTO cann_api_truth_fts(rowid, name, signature, tokenized)
    VALUES (new.id, new.name, new.signature, new.tokenized);
END;

CREATE TRIGGER IF NOT EXISTS truth_ad AFTER DELETE ON cann_api_truth BEGIN
    INSERT INTO cann_api_truth_fts(cann_api_truth_fts, rowid, name, signature, tokenized)
    VALUES('delete', old.id, old.name, old.signature, old.tokenized);
END;

-- 10. Conditional Causal Rule Cards (Precondition + Motif + Action + Pitfall + Effect + EvidenceTier)
CREATE TABLE IF NOT EXISTS causal_rules (
    rule_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    motif TEXT NOT NULL,                -- elementwise | reduction | transpose | gather_scatter | pad_window | matmul_cv | scan_dp | general
    bottleneck TEXT NOT NULL,           -- memory_bound | scalar_overhead | bank_conflict | pipeline_bubble | load_imbalance | launch_overhead | alignment | vector_compute | cube_compute | precision | atomic_contention
    soc_family TEXT DEFAULT 'Ascend910B',
    cann_major TEXT DEFAULT '9',
    precondition TEXT NOT NULL,
    action TEXT NOT NULL,
    pitfall TEXT DEFAULT '',
    api_guardrails TEXT DEFAULT '[]',   -- JSON list of API names
    expected_effect TEXT DEFAULT '',
    evidence_tier TEXT DEFAULT 'tier4_measured_complete',
    source_handle TEXT DEFAULT '',
    tokenized TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rule_motif ON causal_rules(motif);
CREATE INDEX IF NOT EXISTS idx_rule_bn ON causal_rules(bottleneck);

CREATE VIRTUAL TABLE IF NOT EXISTS causal_rules_fts USING fts5(
    title,
    motif,
    bottleneck,
    precondition,
    action,
    pitfall,
    tokenized,
    content='causal_rules',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 0'
);

CREATE TRIGGER IF NOT EXISTS rules_ai AFTER INSERT ON causal_rules BEGIN
    INSERT INTO causal_rules_fts(rowid, title, motif, bottleneck, precondition, action, pitfall, tokenized)
    VALUES (new.rowid, new.title, new.motif, new.bottleneck, new.precondition, new.action, new.pitfall, new.tokenized);
END;

CREATE TRIGGER IF NOT EXISTS rules_ad AFTER DELETE ON causal_rules BEGIN
    INSERT INTO causal_rules_fts(causal_rules_fts, rowid, title, motif, bottleneck, precondition, action, pitfall, tokenized)
    VALUES('delete', old.rowid, old.title, old.motif, old.bottleneck, old.precondition, old.action, old.pitfall, old.tokenized);
END;

-- 11. System metadata / stats
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = get_connection(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    val = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, val),
    )
    conn.commit()


def get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    if not row:
        return default
    try:
        return json.loads(row["value"])
    except Exception:
        return row["value"]
