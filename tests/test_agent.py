import pytest
from langchain_core.documents import Document

from langchain_doc_agent.agent import DocAgent
from langchain_doc_agent.config import Settings
from langchain_doc_agent.llm import NO_CONTEXT_ANSWER, is_followup_question


def test_ingest_splits_and_counts_chunks(empty_agent):
    long_text = " ".join(f"Sentence number {i} about retrieval systems." for i in range(60))
    added = empty_agent.ingest_text("long.md", long_text)
    assert added > 1  # RecursiveCharacterTextSplitter actually split it
    assert empty_agent.chunk_count == added
    assert empty_agent.sources == ["long.md"]


def test_reingest_same_document_does_not_duplicate(agent):
    before = agent.chunk_count
    agent.ingest_text("dup.md", "Embeddings turn text into vectors for search.")
    mid = agent.chunk_count
    agent.ingest_text("dup.md", "Embeddings turn text into vectors for search.")
    assert mid == before + 1
    assert agent.chunk_count == mid  # content-hash IDs overwrite


def test_retriever_top_k_configurable(agent):
    docs = agent.retriever(top_k=2).invoke("What is a vector database?")
    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)


def test_retrieve_returns_scores_and_citation_metadata(agent):
    hits = agent.retrieve("Why does RAG reduce hallucinations?", top_k=3)
    assert hits
    doc, score = hits[0]
    assert doc.metadata["source"] == "rag-architecture.md"
    assert "chunk" in doc.metadata
    assert 0.0 < score <= 1.0


def test_ask_answer_is_grounded_with_citations(agent):
    result = agent.ask("How does retrieval-augmented generation reduce hallucinations?")
    assert result.grounded
    assert result.sources
    assert result.sources[0].source == "rag-architecture.md"
    assert "[1]" in result.answer
    # Extractive offline model: answer sentences come from the cited chunks.
    chunk_text = " ".join(s.text for s in result.sources)
    assert "hallucination" in result.answer.lower()
    assert "hallucinations" in chunk_text


def test_ask_out_of_scope_says_dont_know(agent):
    result = agent.ask("What is the capital of France?")
    assert not result.grounded
    assert result.answer == NO_CONTEXT_ANSWER
    assert result.sources == []


def test_ask_empty_index_says_dont_know(empty_agent):
    result = empty_agent.ask("Anything at all?")
    assert not result.grounded
    assert result.sources == []


def test_ask_rejects_empty_question(agent):
    with pytest.raises(ValueError):
        agent.ask("   ")


def test_followup_question_uses_history(agent):
    first = agent.ask(
        "How does retrieval-augmented generation reduce hallucinations?",
        session_id="s1",
    )
    assert first.grounded
    followup = agent.ask("What about its cost compared with fine-tuning?", session_id="s1")
    assert followup.grounded
    assert "fine-tuning" in followup.answer
    assert followup.sources[0].source == "rag-architecture.md"


def test_session_isolation(agent):
    agent.ask("What is LCEL in LangChain?", session_id="alice")
    agent.ask("What is FAISS?", session_id="bob")
    alice = agent.history("alice")
    bob = agent.history("bob")
    assert len(alice) == 2 and "LCEL" in alice[0]["content"]
    assert len(bob) == 2 and "FAISS" in bob[0]["content"]
    assert agent.history("nobody") == []


def test_clear_session(agent):
    agent.ask("What is a vector database?", session_id="temp")
    assert agent.clear_session("temp") is True
    assert agent.history("temp") == []
    assert agent.clear_session("temp") is False


def test_history_records_user_and_assistant(agent):
    agent.ask("What does FastAPI use for validation?", session_id="h")
    history = agent.history("h")
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[1]["content"]


def test_store_save_and_load_roundtrip(agent, tmp_path):
    store = tmp_path / "store.json"
    agent.save_store(store)
    restored = DocAgent(Settings())
    assert restored.load_store(store) == agent.chunk_count
    result = restored.ask("Which vector database for a small prototype?")
    assert result.grounded
    assert result.sources[0].source == "vector-databases.md"


def test_is_followup_question_heuristic():
    assert is_followup_question("What about its cost?")
    assert not is_followup_question("What is the capital of France?")
    assert not is_followup_question(
        "How does retrieval augmented generation reduce hallucinations in production systems?"
    )
