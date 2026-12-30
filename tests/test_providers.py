import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from langchain_doc_agent import providers
from langchain_doc_agent.config import Settings
from langchain_doc_agent.embeddings import HashingEmbeddings
from langchain_doc_agent.llm import ExtractiveFakeChatModel


def test_offline_defaults_need_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    settings = Settings.from_env({})
    assert settings.llm_provider == "offline"
    assert isinstance(providers.build_chat_model(settings), ExtractiveFakeChatModel)
    assert isinstance(providers.build_embeddings(settings), HashingEmbeddings)


def test_fake_embedding_provider_is_langchain_deterministic_fake():
    settings = Settings(embedding_provider="fake")
    emb = providers.build_embeddings(settings)
    assert isinstance(emb, DeterministicFakeEmbedding)
    assert emb.embed_query("hello") == emb.embed_query("hello")


def test_openai_without_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(providers.ProviderError, match="OPENAI_API_KEY"):
        providers.build_chat_model(Settings(llm_provider="openai"))
    with pytest.raises(providers.ProviderError, match="OPENAI_API_KEY"):
        providers.build_embeddings(Settings(embedding_provider="openai"))


def test_mistral_without_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(providers.ProviderError, match="MISTRAL_API_KEY"):
        providers.build_chat_model(Settings(llm_provider="mistral"))


def test_provider_selection_from_env(monkeypatch):
    # Mock the vendor constructors: selection logic is tested with no
    # network and no real key.
    calls = {}

    class FakeModule:
        class ChatOpenAI:
            def __init__(self, model, temperature):
                calls["chat"] = (model, temperature)

        class OpenAIEmbeddings:
            def __init__(self, model):
                calls["emb"] = model

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setattr(providers, "_import", lambda module, extra: FakeModule)
    settings = Settings.from_env({"LLM_PROVIDER": "openai", "EMBEDDING_PROVIDER": "openai"})
    providers.build_chat_model(settings)
    providers.build_embeddings(settings)
    assert calls["chat"] == ("gpt-4o-mini", 0)
    assert calls["emb"] == "text-embedding-3-small"


def test_missing_provider_package_error_names_extra(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")

    def boom(module, extra):
        raise providers.ProviderError(f'run: pip install ".[{extra}]"')

    monkeypatch.setattr(providers, "_import", boom)
    with pytest.raises(providers.ProviderError, match=r"\[openai\]"):
        providers.build_chat_model(Settings(llm_provider="openai"))


def test_invalid_provider_rejected_by_settings():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        Settings(llm_provider="banana")
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        Settings(embedding_provider="banana")


def test_invalid_chunking_rejected():
    with pytest.raises(ValueError):
        Settings(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        Settings.from_env({"CHUNK_SIZE": "not-a-number"})
