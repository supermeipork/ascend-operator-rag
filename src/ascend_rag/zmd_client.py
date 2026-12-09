"""Federated client for ZMD Wiki (https://wiki.zhongmengdong.tech/) — 30+ CANN/Ascend KBs, 35,156+ cards."""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import requests

from .config import RAGConfig
from .db import get_connection, tokenize_for_fts


class ZMDWikiClient:
    """REST client with SQLite read-through caching and auto-ingestion into local FTS5."""

    def __init__(self, cfg: RAGConfig):
        self.cfg = cfg
        self.base_url = cfg.zmd_base_url
        self.timeout = cfg.zmd_timeout_sec
        self.ttl_sec = cfg.zmd_cache_ttl_hours * 3600.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "ascend-operator-rag/1.0"})

    def _cache_key(self, endpoint: str, params: dict[str, Any]) -> str:
        raw = json.dumps({"ep": endpoint, "p": sorted(params.items())}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def discover(self, force_refresh: bool = False) -> dict[str, Any]:
        key = self._cache_key("/api/discover", {})
        now = time.time()
        conn = get_connection(self.cfg.db_path)
        try:
            if not force_refresh:
                row = conn.execute("SELECT response_json, fetched_at FROM zmd_search_cache WHERE cache_key=?", (key,)).fetchone()
                if row and (now - row["fetched_at"]) < self.ttl_sec:
                    data = json.loads(row["response_json"])
                    data["_cached"] = True
                    return data
            if not self.cfg.zmd_enabled:
                return {"enabled": False, "error": "ZMD Wiki federation disabled"}
            resp = self.session.get(f"{self.base_url}/api/discover", timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            conn.execute(
                "INSERT INTO zmd_search_cache(cache_key, response_json, fetched_at) VALUES(?, ?, ?) "
                "ON CONFLICT(cache_key) DO UPDATE SET response_json=excluded.response_json, fetched_at=excluded.fetched_at",
                (key, json.dumps(data, ensure_ascii=False), now),
            )
            conn.commit()
            data["_cached"] = False
            return data
        except Exception as exc:
            # Fallback to stale cache if offline
            row = conn.execute("SELECT response_json FROM zmd_search_cache WHERE cache_key=?", (key,)).fetchone()
            if row:
                data = json.loads(row["response_json"])
                data["_cached"] = True
                data["_stale_fallback"] = str(exc)
                return data
            return {"enabled": self.cfg.zmd_enabled, "error": str(exc)}
        finally:
            conn.close()

    def search(
        self,
        query: str = "",
        *,
        match: str = "text",
        source: str | None = None,
        domain: str | None = None,
        technology: str | None = None,
        card_type: str | None = None,
        status: str | None = None,
        platform: str | None = None,
        tag: str | None = None,
        limit: int = 8,
        offset: int = 0,
        deep: bool = False,
        snippets: bool = True,
    ) -> dict[str, Any]:
        if not self.cfg.zmd_enabled:
            return {"results": [], "disabled": True}

        params: dict[str, Any] = {
            "match": match,
            "limit": min(max(1, int(limit)), 50),
            "offset": max(0, int(offset)),
            "snippets": 1 if snippets else 0,
            "format": "json",
        }
        if query:
            params["q"] = query
        if source:
            params["source"] = source
        if domain:
            params["domain"] = domain
        if technology:
            params["technology"] = technology
        if card_type:
            params["type"] = card_type
        if status:
            params["status"] = status
        if platform:
            params["platform"] = platform
        if tag:
            params["tag"] = tag
        # deep=1 requires domain or technology per ZMD OpenAPI
        if deep and (domain or technology):
            params["deep"] = 1

        key = self._cache_key("/api/search", params)
        now = time.time()
        conn = get_connection(self.cfg.db_path)
        try:
            row = conn.execute("SELECT response_json, fetched_at FROM zmd_search_cache WHERE cache_key=?", (key,)).fetchone()
            if row and (now - row["fetched_at"]) < self.ttl_sec:
                data = json.loads(row["response_json"])
                data["_cached"] = True
                return data

            resp = self.session.get(f"{self.base_url}/api/search", params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            conn.execute(
                "INSERT INTO zmd_search_cache(cache_key, response_json, fetched_at) VALUES(?, ?, ?) "
                "ON CONFLICT(cache_key) DO UPDATE SET response_json=excluded.response_json, fetched_at=excluded.fetched_at",
                (key, json.dumps(data, ensure_ascii=False), now),
            )
            conn.commit()
            data["_cached"] = False
            return data
        except Exception as exc:
            row = conn.execute("SELECT response_json FROM zmd_search_cache WHERE cache_key=?", (key,)).fetchone()
            if row:
                data = json.loads(row["response_json"])
                data["_cached"] = True
                data["_stale_fallback"] = str(exc)
                return data
            return {"results": [], "error": str(exc)}
        finally:
            conn.close()

    def read_card(self, card_path: str, force_refresh: bool = False) -> dict[str, Any]:
        """Read full Markdown card from ZMD Wiki (with persistent SQLite cache & local FTS5 indexing)."""
        clean_path = card_path.removeprefix("zmd:").removeprefix("/kb/").removesuffix(".md").strip("/")
        now = time.time()
        conn = get_connection(self.cfg.db_path)
        try:
            if not force_refresh:
                row = conn.execute("SELECT * FROM zmd_card_cache WHERE card_path=?", (clean_path,)).fetchone()
                if row and (now - row["fetched_at"]) < self.ttl_sec:
                    return {
                        "path": row["card_path"],
                        "source": row["source"],
                        "title": row["title"],
                        "type": row["card_type"],
                        "status": row["status"],
                        "platforms": json.loads(row["platforms_json"] or "[]"),
                        "tags": json.loads(row["tags_json"] or "[]"),
                        "frontmatter": json.loads(row["frontmatter_json"] or "{}"),
                        "body": row["body"],
                        "content_url": row["content_url"],
                        "_cached": True,
                    }

            if not self.cfg.zmd_enabled:
                return {"path": clean_path, "error": "ZMD Wiki disabled and card not cached locally"}

            resp = self.session.get(
                f"{self.base_url}/api/card",
                params={"p": clean_path, "format": "json"},
                timeout=self.timeout,
            )
            if resp.status_code == 404:
                return {"path": clean_path, "error": f"Card not found on ZMD Wiki: {clean_path}"}
            resp.raise_for_status()
            data = resp.json()

            body = data.get("body") or ""
            source = data.get("source") or clean_path.split("/", 1)[0]
            title = data.get("title") or clean_path.rsplit("/", 1)[-1]
            card_type = data.get("type") or "Doc"
            status = data.get("status") or "stable"
            platforms = data.get("platforms") or []
            tags = data.get("tags") or []
            frontmatter = data.get("frontmatter") or {}
            content_url = data.get("content_url") or f"{self.base_url}/kb/{clean_path}.md"

            conn.execute(
                """
                INSERT INTO zmd_card_cache(
                    card_path, source, title, card_type, status,
                    platforms_json, tags_json, frontmatter_json, body, content_url, fetched_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(card_path) DO UPDATE SET
                    source=excluded.source, title=excluded.title, card_type=excluded.card_type,
                    status=excluded.status, platforms_json=excluded.platforms_json,
                    tags_json=excluded.tags_json, frontmatter_json=excluded.frontmatter_json,
                    body=excluded.body, content_url=excluded.content_url, fetched_at=excluded.fetched_at
                """,
                (
                    clean_path,
                    source,
                    title,
                    card_type,
                    status,
                    json.dumps(platforms, ensure_ascii=False),
                    json.dumps(tags, ensure_ascii=False),
                    json.dumps(frontmatter, ensure_ascii=False),
                    body,
                    content_url,
                    now,
                ),
            )

            # Also auto-index into local unified documents table so future offline/FTS5 queries hit it!
            if self.cfg.zmd_auto_ingest_read_cards and body.strip():
                self._upsert_zmd_doc(conn, clean_path, source, title, card_type, status, platforms, tags, body, content_url)

            conn.commit()
            data["_cached"] = False
            return data
        except Exception as exc:
            row = conn.execute("SELECT * FROM zmd_card_cache WHERE card_path=?", (clean_path,)).fetchone()
            if row:
                return {
                    "path": row["card_path"],
                    "source": row["source"],
                    "title": row["title"],
                    "type": row["card_type"],
                    "status": row["status"],
                    "platforms": json.loads(row["platforms_json"] or "[]"),
                    "tags": json.loads(row["tags_json"] or "[]"),
                    "body": row["body"],
                    "content_url": row["content_url"],
                    "_cached": True,
                    "_stale_fallback": str(exc),
                }
            return {"path": clean_path, "error": str(exc)}
        finally:
            conn.close()

    def _upsert_zmd_doc(
        self,
        conn,
        card_path: str,
        source: str,
        title: str,
        card_type: str,
        status: str,
        platforms: list[str],
        tags: list[str],
        body: str,
        content_url: str,
    ) -> None:
        from .ingest import extract_metadata_tags, split_markdown_chunks

        meta = extract_metadata_tags(f"{title}\n{body}", f"zmd:{card_path}", extra_platforms=platforms)
        chunks = list(split_markdown_chunks(card_path, body, max_chars=4200))
        if not chunks:
            chunks = [{"file": card_path, "heading": title, "line": 1, "text": body}]
        for idx, ch in enumerate(chunks):
            doc_key = f"zmd:{card_path}#{idx}"
            heading = f"{title} > {ch['heading']}" if ch["heading"] and ch["heading"] != title else title
            tokenized = tokenize_for_fts(f"{heading}\n{ch['text']}")
            conn.execute(
                """
                INSERT INTO documents(
                    doc_key, origin, source_id, source_type, layer, file_path, abs_path, url,
                    heading, line_start, text, tokenized,
                    soc_versions, soc_family, cann_versions, cann_major,
                    operators, apis, bottlenecks, evidence_level, verification_status, metadata_json
                ) VALUES(?, 'zmd', ?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_key) DO UPDATE SET
                    heading=excluded.heading, text=excluded.text, tokenized=excluded.tokenized,
                    soc_versions=excluded.soc_versions, soc_family=excluded.soc_family,
                    cann_versions=excluded.cann_versions, cann_major=excluded.cann_major,
                    operators=excluded.operators, apis=excluded.apis, bottlenecks=excluded.bottlenecks,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    doc_key,
                    f"zmd:{source}",
                    f"zmd_{card_type.lower()}",
                    f"zmd:{source}",
                    f"zmd:{card_path}",
                    content_url,
                    heading,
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
                    status,
                    json.dumps({"zmd_source": source, "tags": tags, "type": card_type}, ensure_ascii=False),
                ),
            )

    def sync_domain(
        self,
        *,
        source: str | None = None,
        domain: str | None = None,
        technology: str | None = None,
        query: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        """Pull a batch of high-value ZMD Wiki cards into local SQLite + FTS5 cache."""
        fetched = 0
        errors = 0
        offset = 0
        page_size = min(50, limit)
        synced_paths: list[str] = []

        while fetched < limit:
            batch = self.search(
                query=query,
                source=source,
                domain=domain,
                technology=technology,
                limit=min(page_size, limit - fetched),
                offset=offset,
                snippets=False,
            )
            results = batch.get("results") or []
            if not results:
                break
            for item in results:
                p = item.get("path")
                if not p:
                    continue
                card = self.read_card(p)
                if "error" in card:
                    errors += 1
                else:
                    fetched += 1
                    synced_paths.append(p)
                if fetched >= limit:
                    break
            offset += len(results)
            if len(results) < page_size:
                break

        return {
            "synced_count": fetched,
            "errors": errors,
            "sample_paths": synced_paths[:10],
            "filters": {"source": source, "domain": domain, "technology": technology, "query": query},
        }
