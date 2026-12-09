"""Configuration management for Ascend Operator Intelligence RAG."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass
class RAGConfig:
    project_root: Path
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def target_soc(self) -> str:
        return os.environ.get("ASCEND_RAG_SOC") or self.raw.get("target", {}).get("soc", "Ascend910B4")

    @property
    def target_soc_family(self) -> str:
        soc = self.target_soc
        if soc.upper().startswith("ASCEND910B") or soc.upper().startswith("910B"):
            return "Ascend910B"
        if soc.upper().startswith("ASCEND910C") or soc.upper().startswith("910C"):
            return "Ascend910C"
        if soc.upper().startswith("ASCEND950") or soc.upper().startswith("950"):
            return "Ascend950"
        return self.raw.get("target", {}).get("soc_family", "Ascend910B")

    @property
    def target_cann_version(self) -> str:
        return os.environ.get("ASCEND_RAG_CANN") or str(self.raw.get("target", {}).get("cann_version", "9.2.1"))

    @property
    def target_cann_major(self) -> str:
        return self.target_cann_version.split(".", 1)[0]

    def resolve_path(self, p: str | Path) -> Path:
        path = Path(p)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

    @property
    def cann_api_truth_json(self) -> Path:
        return self.resolve_path(self.raw.get("paths", {}).get("cann_api_truth_json", "corpus/hardware_baselines/cann-9.2.1-api-truth.json"))

    @property
    def platform_ini_path(self) -> Path:
        return self.resolve_path(self.raw.get("paths", {}).get("platform_ini", "corpus/hardware_baselines/Ascend910B4.ini"))

    @property
    def calibration_json_path(self) -> Path:
        return self.resolve_path(self.raw.get("paths", {}).get("calibration_json", "corpus/hardware_baselines/ascend910b4-empirical-calibration.json"))

    @property
    def zmd_curated_dir(self) -> Path:
        return self.resolve_path(self.raw.get("paths", {}).get("zmd_curated_dir", "corpus/zmd_curated"))

    @property
    def db_path(self) -> Path:
        env = os.environ.get("ASCEND_RAG_DB")
        if env:
            return Path(env).resolve()
        return self.resolve_path(self.raw.get("paths", {}).get("db_path", "storage/rag.db"))

    @property
    def profiles_dir(self) -> Path:
        return self.resolve_path(self.raw.get("paths", {}).get("profiles_dir", "storage/profiles"))

    @property
    def local_rag_source(self) -> Path:
        env = os.environ.get("ASCEND_RAG_LOCAL_SOURCE")
        if env:
            return Path(env).resolve()
        return self.resolve_path(
            self.raw.get("paths", {}).get(
                "local_rag_source",
                "vendor/ascend-operator-rag-codex",
            )
        )

    @property
    def extra_corpus_dirs(self) -> list[Path]:
        return [self.resolve_path(p) for p in self.raw.get("paths", {}).get("extra_corpus_dirs", [])]

    @property
    def code_repos(self) -> list[Path]:
        return [self.resolve_path(p) for p in self.raw.get("paths", {}).get("code_repos", [])]

    @property
    def zmd_enabled(self) -> bool:
        env = os.environ.get("ASCEND_RAG_ZMD_ENABLED")
        if env is not None:
            return env.lower() in {"1", "true", "yes", "on"}
        return bool(self.raw.get("zmd_wiki", {}).get("enabled", True))

    @property
    def zmd_base_url(self) -> str:
        return (os.environ.get("ASCEND_RAG_ZMD_URL") or self.raw.get("zmd_wiki", {}).get("base_url", "https://wiki.zhongmengdong.tech")).rstrip("/")

    @property
    def zmd_timeout_sec(self) -> float:
        return float(self.raw.get("zmd_wiki", {}).get("timeout_sec", 12))

    @property
    def zmd_cache_ttl_hours(self) -> float:
        return float(self.raw.get("zmd_wiki", {}).get("cache_ttl_hours", 168))

    @property
    def zmd_auto_ingest_read_cards(self) -> bool:
        return bool(self.raw.get("zmd_wiki", {}).get("auto_ingest_read_cards", True))

    @property
    def vector_dim(self) -> int:
        return int(self.raw.get("retrieval", {}).get("vector_dim", 384))

    @property
    def embedding_api_url(self) -> str:
        return os.environ.get("ASCEND_RAG_EMBEDDING_URL") or self.raw.get("retrieval", {}).get("embedding_api_url", "")

    @property
    def embedding_api_key(self) -> str:
        key_env = self.raw.get("retrieval", {}).get("embedding_api_key_env", "OPENAI_API_KEY")
        return os.environ.get("ASCEND_RAG_EMBEDDING_KEY") or os.environ.get(key_env, "")

    @property
    def embedding_model(self) -> str:
        return os.environ.get("ASCEND_RAG_EMBEDDING_MODEL") or self.raw.get("retrieval", {}).get("embedding_model", "")

    @property
    def weights(self) -> dict[str, float]:
        defaults = {
            "lexical_bm25": 0.30,
            "semantic_vector": 0.20,
            "zmd_remote": 0.25,
            "evidence_quality": 0.15,
            "hardware_compat": 0.10,
        }
        defaults.update(self.raw.get("retrieval", {}).get("weights", {}))
        return defaults

    def hardware_profile(self, soc: str | None = None) -> dict[str, Any]:
        profiles = self.raw.get("hardware_profiles", {})
        key = soc or self.target_soc
        if key in profiles:
            return profiles[key]
        # Normalized lookup
        norm = key.lower().replace("-", "").replace("_", "").replace(" ", "")
        for k, v in profiles.items():
            if k.lower().replace("-", "").replace("_", "") == norm or norm in k.lower():
                return v
        return profiles.get("Ascend910B4", {
            "soc_family": "Ascend910B",
            "aic_count": 20,
            "aiv_count": 40,
            "ub_bytes_per_aiv": 196608,
            "l1_bytes_per_aic": 524288,
            "hbm_peak_gbs": 1200.0,
            "hbm_effective_gbs": 960.0,
            "fp16_cube_tflops": 280.0,
            "fp16_vector_tflops": 17.5,
            "fp32_vector_tflops": 8.75,
            "min_launch_us": 3.5,
            "align_bytes": 32,
            "burst_bytes": 256,
            "bank_count": 32,
            "bank_width_bytes": 32,
        })

    @property
    def runner_cfg(self) -> dict[str, Any]:
        return self.raw.get("runner", {})

    @property
    def http_host(self) -> str:
        return os.environ.get("ASCEND_RAG_HOST") or self.raw.get("http", {}).get("host", "127.0.0.1")

    @property
    def http_port(self) -> int:
        return int(os.environ.get("ASCEND_RAG_PORT") or self.raw.get("http", {}).get("port", 8765))


def load_config(config_path: str | Path | None = None) -> RAGConfig:
    path = Path(config_path or os.environ.get("ASCEND_RAG_CONFIG") or DEFAULT_CONFIG_PATH).resolve()
    raw: dict[str, Any] = {}
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    return RAGConfig(project_root=path.parent, raw=raw)
