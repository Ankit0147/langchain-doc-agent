"""The document Q&A agent: split -> embed -> store -> retrieve -> answer.

Pipeline (all LangChain primitives, composed with LCEL):

    loaders -> RecursiveCharacterTextSplitter -> Embeddings
            -> InMemoryVectorStore -> retriever (top-k, with scores)
            -> ChatPromptTemplate (system + history + question)
            -> chat model -> StrOutputParser

Conversation memory is an explicit per-session list of LangChain messages
passed through a ``MessagesPlaceholder``. (LangChain 1.x deprecates
``RunnableWithMessageHistory`` / ``InMemoryChatMessageHistory`` in favour
of explicit state / LangGraph persistence, so this project keeps session
state itself -- which also makes isolation trivially testable.)
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import loaders
from .config import Settings
from .llm import NO_CONTEXT_ANSWER, is_followup_question
from .providers import build_chat_model, build_embeddings

SYSTEM_PROMPT = """You are a document Q&A assistant. Answer the question using ONLY \
the numbered context chunks below. Cite every claim with its chunk marker, \
e.g. [1]. If the context does not contain the answer, say you don't have \
enough information in the indexed documents. Never invent facts.

<context>
{context}
</context>"""

@dataclass(frozen=True)
class Citation:
    """One retrieved chunk backing an answer."""

    marker: int  # the [n] used in the answer text
    source: str
    chunk: int
    page: int | None
    score: float
    text: str

    def as_dict(self) -> dict:
        return {
            "marker": self.marker,
            "source": self.source,
            "chunk": self.chunk,
            "page": self.page,
            "score": round(self.score, 4),
            "text": self.text,
        }


@dataclass(frozen=True)
class Answer:
    answer: str
    sources: list[Citation]
    session_id: str
    grounded: bool  # False when nothing relevant was retrieved

    def as_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": [s.as_dict() for s in self.sources],
            "session_id": self.session_id,
            "grounded": self.grounded,
        }


@dataclass
class _Session:
    messages: list[BaseMessage] = field(default_factory=list)


class DocAgent:
    """Conversational document Q&A over an in-memory LangChain vector store."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embeddings: Embeddings | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.embeddings = embeddings or build_embeddings(self.settings)
        self.chat_model = chat_model or build_chat_model(self.settings)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.vector_store = InMemoryVectorStore(embedding=self.embeddings)
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()
        self._chunk_count = 0
        self._sources: set[str] = set()
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder("history"),
                ("human", "{question}"),
            ]
        )
        self.chain = prompt | self.chat_model | StrOutputParser()

    # -- ingestion ---------------------------------------------------------
    def ingest_documents(self, documents: list[Document]) -> int:
        """Split and index documents; returns the number of chunks added.

        Chunk IDs are content hashes, so re-ingesting the same document
        overwrites its chunks instead of duplicating them.
        """
        chunks = self.splitter.split_documents(documents)
        per_source: dict[str, int] = {}
        ids: list[str] = []
        for chunk in chunks:
            source = str(chunk.metadata.get("source", "unknown"))
            index = per_source.get(source, 0)
            per_source[source] = index + 1
            chunk.metadata["chunk"] = index
            digest = hashlib.sha1(
                f"{source}\0{index}\0{chunk.page_content}".encode("utf-8")
            ).hexdigest()
            ids.append(digest)
        if chunks:
            with self._lock:
                self.vector_store.add_documents(chunks, ids=ids)
                self._sources.update(per_source)
                self._chunk_count = self._count_stored()
        return len(chunks)

    def _count_stored(self) -> int:
        # InMemoryVectorStore keeps documents in a dict keyed by id.
        store = getattr(self.vector_store, "store", {})
        return len(store) if isinstance(store, dict) else self._chunk_count

    def ingest_text(self, name: str, text: str) -> int:
        return self.ingest_documents(loaders.load_text(name, text))

    def ingest_file(self, path: str | Path) -> int:
        return self.ingest_documents(loaders.load_file(path))

    def ingest_directory(self, directory: str | Path) -> int:
        return self.ingest_documents(loaders.load_directory(directory))

    @property
    def chunk_count(self) -> int:
        return self._chunk_count

    @property
    def sources(self) -> list[str]:
        return sorted(self._sources)

    # -- retrieval ---------------------------------------------------------
    def retriever(self, top_k: int | None = None) -> VectorStoreRetriever:
        """The standard LangChain retriever view of the vector store."""
        return self.vector_store.as_retriever(
            search_kwargs={"k": top_k or self.settings.top_k}
        )

    def retrieve(
        self, question: str, top_k: int | None = None
    ) -> list[tuple[Document, float]]:
        """Top-k chunks with cosine scores, below-threshold hits dropped."""
        if self._chunk_count == 0:
            return []
        k = top_k or self.settings.top_k
        hits = self.vector_store.similarity_search_with_score(question, k=k)
        return [(doc, score) for doc, score in hits if score >= self.settings.min_score]

    # -- conversation ------------------------------------------------------
    def _retrieval_query(self, question: str, history: list[BaseMessage]) -> str:
        """Expand short/pronoun follow-ups with the previous question's terms.

        A deterministic stand-in for LLM query condensation: "What about
        its cost?" alone retrieves nothing useful, so the previous user
        question is appended for retrieval (the model still sees the
        original question plus full history).
        """
        previous = [m for m in history if isinstance(m, HumanMessage)]
        if is_followup_question(question) and previous:
            return f"{previous[-1].content} {question}"
        return question

    def ask(
        self, question: str, session_id: str = "default", top_k: int | None = None
    ) -> Answer:
        if not question.strip():
            raise ValueError("question must not be empty")
        with self._lock:
            session = self._sessions.setdefault(session_id, _Session())
            history = list(session.messages)

        hits = self.retrieve(self._retrieval_query(question, history), top_k=top_k)
        citations = [
            Citation(
                marker=i + 1,
                source=str(doc.metadata.get("source", "unknown")),
                chunk=int(doc.metadata.get("chunk", 0)),
                page=doc.metadata.get("page"),
                score=score,
                text=doc.page_content,
            )
            for i, (doc, score) in enumerate(hits)
        ]
        if not citations:
            answer_text, grounded = NO_CONTEXT_ANSWER, False
        else:
            context = "\n\n".join(
                f"[{c.marker}] (source: {c.source}"
                + (f", page {c.page}" if c.page else "")
                + f", chunk {c.chunk})\n{c.text}"
                for c in citations
            )
            answer_text = self.chain.invoke(
                {"context": context, "history": history, "question": question}
            ).strip()
            grounded = answer_text != NO_CONTEXT_ANSWER

        with self._lock:
            session.messages.append(HumanMessage(content=question))
            session.messages.append(AIMessage(content=answer_text))
        return Answer(
            answer=answer_text,
            sources=citations if grounded else [],
            session_id=session_id,
            grounded=grounded,
        )

    def history(self, session_id: str) -> list[dict[str, str]]:
        session = self._sessions.get(session_id)
        if session is None:
            return []
        return [
            {
                "role": "user" if isinstance(m, HumanMessage) else "assistant",
                "content": str(m.content),
            }
            for m in session.messages
        ]

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    # -- persistence (CLI ingest -> ask across processes) -------------------
    def save_store(self, path: str | Path) -> None:
        self.vector_store.dump(str(path))

    def load_store(self, path: str | Path) -> int:
        """Load a store saved by :meth:`save_store`; returns chunk count.

        The embedding provider/dimension must match the one used at ingest
        time, otherwise similarity scores are meaningless.
        """
        self.vector_store = InMemoryVectorStore.load(
            str(path), embedding=self.embeddings
        )
        self._chunk_count = self._count_stored()
        store = getattr(self.vector_store, "store", {})
        if isinstance(store, dict):
            self._sources = {
                str(entry.get("metadata", {}).get("source", "unknown"))
                for entry in store.values()
                if isinstance(entry, dict)
            }
        return self._chunk_count
