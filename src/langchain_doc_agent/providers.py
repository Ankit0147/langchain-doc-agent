"""Provider factories: offline by default, real providers via env vars.

Imports for OpenAI / Mistral / Ollama are lazy, so the offline path never
needs those packages installed. If a provider is selected but its package
or API key is missing, you get one clear error saying what to install/set
instead of a stack trace from deep inside a vendor SDK.

API keys are read from the environment by the provider packages
(``OPENAI_API_KEY``, ``MISTRAL_API_KEY``); Ollama runs locally and needs no
key. Keys are never accepted as function arguments here, logged, or stored.
"""

from __future__ import annotations

import os

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings
from .embeddings import HashingEmbeddings
from .llm import ExtractiveFakeChatModel

_DEFAULT_CHAT_MODELS = {
    "openai": "gpt-4o-mini",
    "mistral": "mistral-small-latest",
    "ollama": "llama3.1",
}
_DEFAULT_EMBEDDING_MODELS = {
    "openai": "text-embedding-3-small",
    "mistral": "mistral-embed",
    "ollama": "nomic-embed-text",
}


class ProviderError(RuntimeError):
    """Selected provider is not installed or not configured."""


def _require_env(name: str, provider: str) -> None:
    if not os.environ.get(name, "").strip():
        raise ProviderError(
            f"{provider} selected but {name} is not set. "
            f"Export {name} (see .env.example) or use the offline provider."
        )


def _import(module: str, extra: str):
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:
        raise ProviderError(
            f"provider package {module!r} is not installed; "
            f'run: pip install ".[{extra}]"'
        ) from exc


def build_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider
    model = settings.chat_model or _DEFAULT_CHAT_MODELS.get(provider, "")
    if provider == "offline":
        return ExtractiveFakeChatModel()
    if provider == "openai":
        _require_env("OPENAI_API_KEY", "OpenAI")
        return _import("langchain_openai", "openai").ChatOpenAI(model=model, temperature=0)
    if provider == "mistral":
        _require_env("MISTRAL_API_KEY", "Mistral")
        return _import("langchain_mistralai", "mistral").ChatMistralAI(
            model=model, temperature=0
        )
    if provider == "ollama":
        return _import("langchain_ollama", "ollama").ChatOllama(
            model=model, base_url=settings.ollama_base_url, temperature=0
        )
    raise ProviderError(f"unknown LLM provider: {provider!r}")  # Settings validates first


def build_embeddings(settings: Settings) -> Embeddings:
    provider = settings.embedding_provider
    model = settings.embedding_model or _DEFAULT_EMBEDDING_MODELS.get(provider, "")
    if provider == "hashing":
        return HashingEmbeddings()
    if provider == "fake":
        # LangChain's own deterministic fake: stable vectors, but with no
        # lexical/semantic relationship between texts. Useful only to test
        # plumbing; retrieval quality will be random. Prefer "hashing".
        return DeterministicFakeEmbedding(size=512)
    if provider == "openai":
        _require_env("OPENAI_API_KEY", "OpenAI")
        return _import("langchain_openai", "openai").OpenAIEmbeddings(model=model)
    if provider == "mistral":
        _require_env("MISTRAL_API_KEY", "Mistral")
        return _import("langchain_mistralai", "mistral").MistralAIEmbeddings(model=model)
    if provider == "ollama":
        return _import("langchain_ollama", "ollama").OllamaEmbeddings(
            model=model, base_url=settings.ollama_base_url
        )
    raise ProviderError(f"unknown embedding provider: {provider!r}")
