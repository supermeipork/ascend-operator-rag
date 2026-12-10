"""Pluggable Neural Dense Embedding & Cross-Encoder Reranker Engine.

Priority order:
  1. External OpenAI-compatible Embedding / Reranker API (if configured in config.yaml / env)
  2. Local ONNX CPU Neural models via `fastembed` (BAAI/bge-small-zh-v1.5 + BAAI/bge-reranker-v2-m3-int8 / ms-marco)
  3. Zero-dependency deterministic numpy signed n-gram projection (always available offline!)
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Any

import numpy as np
import requests

from .config import RAGConfig

try:
    from fastembed import TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    HAS_FASTEMBED = True
except Exception:
    TextEmbedding = None
    TextCrossEncoder = None
    HAS_FASTEMBED = False


def hash_embed(text: str, dim: int = 384) -> np.ndarray:
    """Fast zero-dep fallback embedding (word + char-trigram + CJK-bigram signed projection)."""
    vec = np.zeros(dim, dtype=np.float32)
    if not text:
        return vec
    low = text.lower()
    feats: list[tuple[str, float]] = []
    for tok in re.findall(r"[a-z0-9_]{2,}", low):
        feats.append((f"w:{tok}", 1.5))
        if len(tok) >= 4:
            for i in range(0, min(len(tok) - 2, 12)):
                feats.append((f"c:{tok[i:i+3]}", 0.5))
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


class NeuralEngine:
    """Lazy-loaded neural embedding & cross-encoder reranking backend with graceful fallback."""

    def __init__(self, cfg: RAGConfig):
        self.cfg = cfg
        self._embedder = None
        self._reranker = None
        self._embed_backend = "uninitialized"
        self._rerank_backend = "uninitialized"
        self._embed_dim = cfg.vector_dim

    @property
    def local_embed_model_name(self) -> str:
        return (
            os.environ.get("ASCEND_RAG_LOCAL_EMBED_MODEL")
            or self.cfg.raw.get("retrieval", {}).get("local_embedding_model", "BAAI/bge-small-zh-v1.5")
        )

    @property
    def local_rerank_model_name(self) -> str:
        return (
            os.environ.get("ASCEND_RAG_LOCAL_RERANK_MODEL")
            or self.cfg.raw.get("retrieval", {}).get("local_reranker_model", "Xenova/ms-marco-MiniLM-L-6-v2")
        )

    @property
    def use_local_neural(self) -> bool:
        env = os.environ.get("ASCEND_RAG_NEURAL")
        if env is not None:
            return env.lower() in {"1", "true", "yes", "on"}
        return bool(self.cfg.raw.get("retrieval", {}).get("enable_local_neural", True))

    def _init_embedder(self) -> None:
        if self._embed_backend != "uninitialized":
            return
        if self.cfg.embedding_api_url and self.cfg.embedding_model:
            self._embed_backend = f"api:{self.cfg.embedding_model}"
            return
        if HAS_FASTEMBED and self.use_local_neural:
            try:
                threads = min(8, os.cpu_count() or 4)
                self._embedder = TextEmbedding(model_name=self.local_embed_model_name, threads=threads)
                # Probe dim
                sample = next(iter(self._embedder.embed(["Ascend910B4"])))
                self._embed_dim = int(len(sample))
                self._embed_backend = f"fastembed:{self.local_embed_model_name}"
                return
            except Exception:
                self._embedder = None
        self._embed_backend = f"local-hash-{self.cfg.vector_dim}"
        self._embed_dim = self.cfg.vector_dim

    def _init_reranker(self) -> None:
        if self._rerank_backend != "uninitialized":
            return
        rerank_url = os.environ.get("ASCEND_RAG_RERANK_URL") or self.cfg.raw.get("retrieval", {}).get("reranker_api_url", "")
        if rerank_url:
            self._rerank_backend = f"api:{rerank_url}"
            return
        if HAS_FASTEMBED and self.use_local_neural:
            try:
                self._reranker = TextCrossEncoder(model_name=self.local_rerank_model_name)
                self._rerank_backend = f"fastembed:{self.local_rerank_model_name}"
                return
            except Exception:
                self._reranker = None
        self._rerank_backend = "none"

    @property
    def embed_model_id(self) -> str:
        self._init_embedder()
        return self._embed_backend

    @property
    def rerank_model_id(self) -> str:
        self._init_reranker()
        return self._rerank_backend

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, str]:
        """Batch-embed texts into normalized float32 vectors."""
        self._init_embedder()
        if not texts:
            return np.zeros((0, self._embed_dim), dtype=np.float32), self._embed_backend

        if self._embed_backend.startswith("api:"):
            vecs = []
            headers = {"Content-Type": "application/json"}
            if self.cfg.embedding_api_key:
                headers["Authorization"] = f"Bearer {self.cfg.embedding_api_key}"
            for i in range(0, len(texts), batch_size):
                batch = [t[:2000] for t in texts[i : i + batch_size]]
                r = requests.post(
                    self.cfg.embedding_api_url,
                    headers=headers,
                    json={"model": self.cfg.embedding_model, "input": batch},
                    timeout=30,
                )
                r.raise_for_status()
                for item in r.json()["data"]:
                    v = np.asarray(item["embedding"], dtype=np.float32)
                    n = float(np.linalg.norm(v))
                    vecs.append(v / n if n > 1e-8 else v)
            return np.vstack(vecs), self._embed_backend

        if self._embedder is not None:
            # 512 chars (~220-260 tokens) keeps BGE-small-zh sharp (heading + core content) & 4-5x faster on CPU ONNX
            clipped = [t[:512] for t in texts]
            arr = np.vstack([np.asarray(v, dtype=np.float32) for v in self._embedder.embed(clipped, batch_size=batch_size)])
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), arr)
            return arr.astype(np.float32), self._embed_backend

        arr = np.vstack([hash_embed(t, dim=self.cfg.vector_dim) for t in texts])
        return arr.astype(np.float32), self._embed_backend

    def embed_query(self, query: str, target_model: str | None = None, target_dim: int | None = None) -> np.ndarray:
        """Embed a single query matching the model/dim stored in doc_vectors."""
        if target_model and target_model.startswith("local-hash-"):
            return hash_embed(query, dim=target_dim or self.cfg.vector_dim)
        arr, _ = self.embed_texts([query], batch_size=1)
        vec = arr[0]
        if target_dim and vec.shape[0] != target_dim:
            return hash_embed(query, dim=target_dim)
        return vec

    def rerank(self, query: str, documents: list[str]) -> list[float] | None:
        """Compute cross-encoder relevance scores (normalized 0..1) for candidate passages."""
        if not documents:
            return []
        self._init_reranker()
        if self._reranker is not None:
            try:
                clipped = [d[:900] for d in documents]
                raw = [float(s) for s in self._reranker.rerank(query, clipped)]
                # Sigmoid normalization to [0, 1]
                return [float(1.0 / (1.0 + np.exp(-max(-15.0, min(15.0, x))))) for x in raw]
            except Exception:
                return None
        return None
