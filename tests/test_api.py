import pytest
from fastapi.testclient import TestClient

from langchain_doc_agent.agent import DocAgent
from langchain_doc_agent.api import create_app
from langchain_doc_agent.config import Settings


@pytest.fixture()
def client() -> TestClient:
    agent = DocAgent(Settings(load_sample_docs=False))
    return TestClient(create_app(agent=agent, settings=Settings(load_sample_docs=False)))


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "offline"
    assert body["embedding_provider"] == "hashing"
    assert body["chunks_indexed"] == 0


def test_ingest_text_then_ask_with_citations(client):
    ingest = client.post(
        "/ingest",
        json={
            "name": "notes.md",
            "text": "LangChain retrievers fetch relevant chunks for a question. "
            "Citations show which document each chunk came from.",
        },
    )
    assert ingest.status_code == 201
    assert ingest.json()["chunks_added"] >= 1

    ask = client.post(
        "/ask",
        json={"question": "What do LangChain retrievers fetch?", "session_id": "api-1"},
    )
    assert ask.status_code == 200
    body = ask.json()
    assert body["grounded"] is True
    assert body["sources"][0]["source"] == "notes.md"
    assert "chunk" in body["sources"][0]
    assert body["session_id"] == "api-1"


def test_ask_out_of_scope_is_not_grounded(client):
    client.post("/ingest", json={"name": "a.md", "text": "Embeddings are vectors."})
    body = client.post("/ask", json={"question": "Who won the football match?"}).json()
    assert body["grounded"] is False
    assert body["sources"] == []


def test_ingest_upload_markdown(client):
    response = client.post(
        "/ingest/upload",
        files={"file": ("guide.md", b"# Guide\n\nVector stores index embedding vectors.", "text/markdown")},
    )
    assert response.status_code == 201
    assert response.json()["source"] == "guide.md"


def test_ingest_upload_rejects_unsupported_type(client):
    response = client.post(
        "/ingest/upload",
        files={"file": ("data.exe", b"MZ....", "application/octet-stream")},
    )
    assert response.status_code == 415


def test_session_history_and_delete(client):
    client.post(
        "/ingest",
        json={"name": "a.md", "text": "FastAPI validates requests with Pydantic models."},
    )
    client.post(
        "/ask",
        json={"question": "How does FastAPI validate requests?", "session_id": "s9"},
    )
    history = client.get("/sessions/s9/history").json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant"]

    deleted = client.delete("/sessions/s9").json()
    assert deleted["cleared"] is True
    assert client.get("/sessions/s9/history").json()["messages"] == []


def test_ask_validation_error(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "hi", "top_k": 0}).status_code == 422
