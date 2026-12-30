"""Runtime configuration, read from environment variables only.

No API key is required for the default (offline) configuration. Real
providers are selected with ``LLM_PROVIDER`` / ``EMBEDDING_PROVIDER`` and
their keys are read from the environment by the provider packages
themselves -- keys are never hard-coded, logged, or stored in this repo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

LLM_PROVIDERS = ("offline", "openai", "mistral", "ollama")
EMBEDDING_PROVIDERS = ("hashing", "fake", "openai", "mistral", "ollama")


@dataclass(frozen=True)
class Settings:
    """All knobs for the agent, with offline-first defaults."""

    llm_provider: str = "offline"
    embedding_provider: str = "hashing"
    chat_model: str = ""  # empty -> provider default (see providers.py)
    embedding_model: str = ""  # empty -> provider default
    ollama_base_url: str = "http://localhost:11434"
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    min_score: float = 0.05
    docs_dir: str = "sample_docs"
    load_sample_docs: bool = True
    store_path: str = ".doc-agent-store.json"

    def __post_init__(self) -> None:
        if self.llm_provider not in LLM_PROVIDERS:
            raise ValueError(
                f"LLM_PROVIDER must be one of {LLM_PROVIDERS}, got {self.llm_provider!r}"
            )
        if self.embedding_provider not in EMBEDDING_PROVIDERS:
            raise ValueError(
                "EMBEDDING_PROVIDER must be one of "
                f"{EMBEDDING_PROVIDERS}, got {self.embedding_provider!r}"
            )
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and < CHUNK_SIZE")
        if self.top_k <= 0:
            raise ValueError("TOP_K must be positive")
        if not 0.0 <= self.min_score <= 1.0:
            raise ValueError("MIN_SCORE must be between 0 and 1")

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env

        def _int(name: str, default: int) -> int:
            raw = e.get(name, "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer, got {raw!r}") from exc

        def _float(name: str, default: float) -> float:
            raw = e.get(name, "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number, got {raw!r}") from exc

        defaults = cls()
        return cls(
            llm_provider=e.get("LLM_PROVIDER", defaults.llm_provider).strip().lower(),
            embedding_provider=e.get(
                "EMBEDDING_PROVIDER", defaults.embedding_provider
            )
            .strip()
            .lower(),
            chat_model=e.get("CHAT_MODEL", "").strip(),
            embedding_model=e.get("EMBEDDING_MODEL", "").strip(),
            ollama_base_url=e.get(
                "OLLAMA_BASE_URL", defaults.ollama_base_url
            ).strip(),
            chunk_size=_int("CHUNK_SIZE", defaults.chunk_size),
            chunk_overlap=_int("CHUNK_OVERLAP", defaults.chunk_overlap),
            top_k=_int("TOP_K", defaults.top_k),
            min_score=_float("MIN_SCORE", defaults.min_score),
            docs_dir=e.get("DOCS_DIR", defaults.docs_dir).strip(),
            load_sample_docs=e.get("LOAD_SAMPLE_DOCS", "1").strip() not in ("0", "false", "no"),
            store_path=e.get("STORE_PATH", defaults.store_path).strip(),
        )
