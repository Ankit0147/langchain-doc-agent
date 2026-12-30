"""FastAPI layer -- the only module that imports FastAPI.

Endpoints:
    GET    /health                      liveness + index/provider status
    POST   /ingest                      ingest raw text as a document
    POST   /ingest/upload               ingest an uploaded .txt/.md/.pdf file
    POST   /ask                         conversational Q&A with citations
    GET    /sessions/{session_id}/history
    DELETE /sessions/{session_id}

Run: ``uvicorn langchain_doc_agent.api:app --reload``
Interactive docs at http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import loaders
from .agent import DocAgent
from .config import Settings

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB
MAX_TEXT_CHARS = 200_000


class IngestRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200, examples=["notes.md"])
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2_000)
    session_id: str = Field("default", min_length=1, max_length=128)
    top_k: int | None = Field(None, ge=1, le=20)


def create_app(agent: DocAgent | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or (agent.settings if agent else Settings.from_env())
    agent = agent or DocAgent(settings)
    if settings.load_sample_docs and agent.chunk_count == 0:
        docs_dir = Path(settings.docs_dir)
        if docs_dir.is_dir():
            agent.ingest_directory(docs_dir)

    app = FastAPI(
        title="langchain-doc-agent",
        description=(
            "Conversational document Q&A with LangChain: ingest txt/md/pdf, "
            "ask questions, get answers with cited source chunks. Runs "
            "offline by default (lexical hashing embeddings + extractive "
            "fake LLM); set LLM_PROVIDER/EMBEDDING_PROVIDER for real models."
        ),
        version="0.1.0",
    )
    app.state.agent = agent

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "llm_provider": settings.llm_provider,
            "embedding_provider": settings.embedding_provider,
            "chunks_indexed": agent.chunk_count,
            "sources": agent.sources,
        }

    @app.post("/ingest", status_code=201)
    def ingest(request: IngestRequest) -> dict:
        try:
            chunks = agent.ingest_text(request.name, request.text)
        except loaders.LoaderError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"source": request.name, "chunks_added": chunks, "chunks_indexed": agent.chunk_count}

    @app.post("/ingest/upload", status_code=201)
    async def ingest_upload(file: UploadFile = File(...)) -> dict:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in loaders.SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail=f"unsupported file type {suffix!r}; supported: "
                + ", ".join(loaders.SUPPORTED_SUFFIXES),
            )
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="file exceeds 5 MiB limit")
        # Loaders work on paths; write to a temp file with the real name so
        # citations show the uploaded file name, then clean up.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / Path(file.filename).name
            path.write_bytes(data)
            try:
                chunks = agent.ingest_file(path)
            except loaders.LoaderError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "source": Path(file.filename).name,
            "chunks_added": chunks,
            "chunks_indexed": agent.chunk_count,
        }

    @app.post("/ask")
    def ask(request: AskRequest) -> dict:
        result = agent.ask(
            request.question, session_id=request.session_id, top_k=request.top_k
        )
        return result.as_dict()

    @app.get("/sessions/{session_id}/history")
    def session_history(session_id: str) -> dict:
        return {"session_id": session_id, "messages": agent.history(session_id)}

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict:
        return {"session_id": session_id, "cleared": agent.clear_session(session_id)}

    return app


app = create_app()
