# langchain-doc-agent

A conversational document Q&A agent built properly on **LangChain** —
document loaders, `RecursiveCharacterTextSplitter`, embeddings, an
in-memory vector store, a top-k retriever, an LCEL chain
(`ChatPromptTemplate | chat model | StrOutputParser`) with per-session
conversation memory, and **cited sources on every answer**. Served over a
FastAPI REST API and a CLI.

It runs **fully offline with no API key** out of the box, and plugs into
real providers (OpenAI / Mistral / Ollama) through environment variables
when you want generated answers and semantic embeddings.

> **Honest scope — read this first.** Offline mode uses two labelled
> stand-ins so the whole pipeline runs and is testable without a key or a
> model download:
>
> - **Embeddings:** a deterministic *lexical hashing* embedding
>   (bag-of-words hashed into a 512-dim vector, implementing LangChain's
>   `Embeddings` interface). It matches shared words, **not meaning** —
>   "car" and "automobile" do not match.
> - **Chat model:** an *extractive fake* (`SimpleChatModel` subclass) that
>   returns the best-matching sentence(s) from the retrieved chunks with
>   `[n]` citation markers. It cannot hallucinate text that is not in your
>   documents, but it also cannot reason, paraphrase, or synthesise.
>
> Real semantic quality needs a real provider — see
> [Provider configuration](#provider-configuration). Everything else
> (loaders, splitter, vector store, retriever, prompt, memory, API) is the
> identical code path in both modes.

## Problem

"Chat with your documents" demos usually die at the first step: they need
a paid API key before they do anything, and their answers cannot be traced
back to a source. This project implements the full RAG loop — ingest →
split → embed → index → retrieve → answer with citations → follow-up
questions with memory — in a way that a reviewer can clone, run, and test
in two minutes with no key, then point at OpenAI/Mistral/Ollama by
changing two environment variables.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        CLI[CLI<br/>demo / ingest / ask / chat / eval]
        API[FastAPI REST API<br/>/ingest /ask /health /sessions]
    end
    subgraph Ingestion
        LOAD[Loaders<br/>TextLoader txt/md<br/>PyPDFLoader pdf, per page]
        SPLIT[RecursiveCharacterTextSplitter<br/>800 chars, 120 overlap]
        EMB[Embeddings<br/>hashing offline /<br/>OpenAI / Mistral / Ollama]
        VS[(InMemoryVectorStore<br/>content-hash chunk IDs)]
    end
    subgraph Answering
        RET[Retriever<br/>top-k + cosine scores]
        PROMPT[ChatPromptTemplate<br/>system + history + question]
        LLM[Chat model<br/>extractive fake offline /<br/>OpenAI / Mistral / Ollama]
        OUT[StrOutputParser<br/>answer + cited chunks]
        MEM[(Per-session history<br/>LangChain messages)]
    end
    CLI --> LOAD
    API --> LOAD
    LOAD --> SPLIT --> EMB --> VS
    CLI --> RET
    API --> RET
    VS --> RET --> PROMPT --> LLM --> OUT
    MEM --> PROMPT
    OUT --> MEM
```

Module layout:

```
src/langchain_doc_agent/
  config.py       Settings from env vars (providers, chunking, top-k)
  loaders.py      txt/md via TextLoader, PDF via PyPDFLoader/pypdf
  embeddings.py   HashingEmbeddings (offline, deterministic, lexical)
  llm.py          ExtractiveFakeChatModel (offline, grounded, labelled)
  providers.py    Lazy factories for OpenAI / Mistral / Ollama / offline
  agent.py        DocAgent: split -> store -> retrieve -> LCEL chain + memory
  evaluation.py   Hit-rate@k + MRR over a labelled question set
  api.py          FastAPI layer (only module that imports FastAPI)
  cli.py          demo / ingest / ask / chat / eval commands
sample_docs/      4 sample documents (labelled sample data)
eval/             17 labelled retrieval questions over the sample corpus
scripts/          evaluate.py runner
tests/            50 tests (pytest), all offline
```

## Features

- **Real LangChain pipeline** (verified against langchain-core 1.9.8,
  langchain-text-splitters 1.2.0, langchain-community 0.4.2): loaders →
  `RecursiveCharacterTextSplitter` → `Embeddings` → `InMemoryVectorStore`
  → retriever → LCEL chain with `MessagesPlaceholder` history.
- **Citations on every answer**: source file, chunk index, PDF page when
  applicable, cosine score, and the full chunk text. No relevant chunk →
  the agent says it doesn't have enough information instead of guessing
  (`grounded: false` in the API).
- **Conversation memory**: per-session history; follow-ups like
  *"What about its cost compared with fine-tuning?"* retrieve using the
  previous question's terms and the model sees the full history. Sessions
  are isolated and deletable.
- **Idempotent ingestion**: chunk IDs are content hashes, so re-ingesting
  the same document overwrites its chunks instead of duplicating them.
- **PDF support**: one document per page with 1-based page citations
  (PyPDFLoader + pypdf; clear error if pypdf is missing, never silent
  empty text).
- **Provider-pluggable**: `LLM_PROVIDER` / `EMBEDDING_PROVIDER` select
  offline, OpenAI, Mistral, or Ollama; provider packages are lazy-imported
  optional extras and keys come only from the environment.
- **Evaluation harness**: hit-rate@k and MRR over 17 labelled questions.
- **Docker + CI**: non-root image with healthcheck; GitHub Actions runs
  the offline test suite, CLI demo, and evaluation on Python 3.11/3.12.

## Quickstart (offline, no API key)

Requires Python ≥ 3.10.

```bash
git clone https://github.com/Ankit0147/langchain-doc-agent.git
cd langchain-doc-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

langchain-doc-agent demo        # Q&A over the bundled sample docs
langchain-doc-agent eval        # retrieval hit-rate / MRR
python -m pytest -q             # 50 tests, all offline
```

Ingest your own documents and ask questions (the store persists to
`.doc-agent-store.json` between CLI runs):

```bash
langchain-doc-agent ingest ~/notes/ paper.pdf
langchain-doc-agent ask "What does the paper conclude about chunk size?"
langchain-doc-agent chat        # interactive, with session memory
```

REST API:

```bash
uvicorn langchain_doc_agent.api:app --reload
# interactive docs at http://127.0.0.1:8000/docs
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How does RAG reduce hallucinations?", "session_id": "demo"}'
```

Docker:

```bash
docker build -t langchain-doc-agent .
docker run -p 8000:8000 langchain-doc-agent
```

## Example output (actual, from `langchain-doc-agent demo`)

```text
Indexed 10 chunk(s) from 4 sample document(s) in sample_docs/
Providers: llm=offline embeddings=hashing (offline defaults: lexical hashing embeddings + extractive fake LLM)

Q: What does LangChain provide for building LLM applications?
A: LangChain is a framework for building applications powered by large language models. [1] It provides composable building blocks for prompts, chat models, document loaders, text splitters, embeddings, vector stores, retrievers, and output parsers, so developers can assemble an LLM application from tested parts instead of writing glue code from scratch. [1]
Sources:
  [1] langchain-overview.md, chunk 0 (score 0.264)
  [2] langchain-overview.md, chunk 2 (score 0.244)
  [3] vector-databases.md, chunk 1 (score 0.098)
  [4] fastapi-notes.txt, chunk 0 (score 0.093)

Q: How does retrieval-augmented generation reduce hallucinations?
A: Retrieval-augmented generation, or RAG, answers questions by first retrieving relevant passages from a document collection and then giving those passages to a language model as context. [1] RAG reduces hallucinations because the answer is grounded in retrieved source text that can be cited and checked. [1]
Sources:
  [1] rag-architecture.md, chunk 0 (score 0.268)
  ...

Q: What about its cost compared with fine-tuning?
A: ... Compared with fine-tuning, RAG is usually cheaper and faster to update: adding a new document means embedding and indexing it, not retraining model weights. [2]
Sources:
  [1] rag-architecture.md, chunk 0 (score 0.190)
  [2] rag-architecture.md, chunk 1 (score 0.154)
  ...

Q: What is the capital of France?
A: I don't have enough information in the indexed documents to answer that. Try ingesting a relevant document, or rephrasing the question.
```

Note the third question is a follow-up — it only makes sense with the
previous turn in memory — and the last one is out of scope, so the agent
refuses rather than inventing an answer.

Retrieval evaluation on the sample corpus (17 labelled questions):

```text
Retrieval eval on 17 labelled questions (sample corpus, top_k=3):
  hit-rate@3: 1.000
  MRR:          1.000
```

Small, clean sample corpus — treat this as a regression signal that the
pipeline retrieves the right document, **not** as a benchmark.

## Provider configuration

Copy `.env.example` to `.env` (or export the variables). Defaults need no
key and make no network calls.

| Variable | Values | Default | Notes |
|---|---|---|---|
| `LLM_PROVIDER` | `offline` \| `openai` \| `mistral` \| `ollama` | `offline` | `offline` = extractive fake |
| `EMBEDDING_PROVIDER` | `hashing` \| `fake` \| `openai` \| `mistral` \| `ollama` | `hashing` | `fake` = LangChain `DeterministicFakeEmbedding` (plumbing tests only; retrieval is random) |
| `CHAT_MODEL` | model name | provider default | e.g. `gpt-4o-mini`, `mistral-small-latest`, `llama3.1` |
| `EMBEDDING_MODEL` | model name | provider default | e.g. `text-embedding-3-small`, `mistral-embed`, `nomic-embed-text` |
| `OPENAI_API_KEY` | secret | — | required only for OpenAI; env only, never committed |
| `MISTRAL_API_KEY` | secret | — | required only for Mistral |
| `OLLAMA_BASE_URL` | URL | `http://localhost:11434` | local Ollama server, no key |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | int | `800` / `120` | splitter settings |
| `TOP_K` / `MIN_SCORE` | int / float | `4` / `0.05` | retriever settings |
| `DOCS_DIR` / `LOAD_SAMPLE_DOCS` | path / `0\|1` | `sample_docs` / `1` | API startup ingestion |
| `STORE_PATH` | path | `.doc-agent-store.json` | CLI persisted store |

Install the provider extra you use, then switch two variables:

```bash
pip install ".[openai]"        # or .[mistral] / .[ollama] / .[all-providers]
export LLM_PROVIDER=openai EMBEDDING_PROVIDER=openai OPENAI_API_KEY=...
langchain-doc-agent demo
```

Selecting a provider without its package or key fails fast with one clear
error naming what to install/set. Changing the embedding provider/model
means re-ingesting: vectors from different models are not comparable.

## API reference

| Method & path | Body / params | Returns |
|---|---|---|
| `GET /health` | — | status, providers, chunks indexed, sources |
| `POST /ingest` | `{"name": "notes.md", "text": "..."}` | `201 {source, chunks_added, chunks_indexed}` |
| `POST /ingest/upload` | multipart file (`.txt/.md/.pdf`, ≤ 5 MiB) | `201` as above; `415` unsupported type, `413` too large |
| `POST /ask` | `{"question": "...", "session_id": "s1", "top_k": 4}` | `{answer, sources: [{marker, source, chunk, page, score, text}], session_id, grounded}` |
| `GET /sessions/{id}/history` | — | `{session_id, messages: [{role, content}]}` |
| `DELETE /sessions/{id}` | — | `{session_id, cleared}` |

Validation errors return FastAPI's standard `422` with field detail.

## Design decisions

- **Depend only on the LangChain packages actually imported.**
  LangChain 1.x is split into `langchain-core` (abstractions + LCEL),
  `langchain-text-splitters`, `langchain-community` (loaders), and
  per-provider packages. The top-level `langchain` package (agents) is not
  needed for a retrieval chain, so it is not a dependency. Note:
  `langchain-community` is sunset upstream; it is used only for
  `TextLoader`/`PyPDFLoader`, each with a dependency-free/pypdf fallback,
  so swapping loaders later is a one-file change.
- **Hashing embeddings instead of `DeterministicFakeEmbedding` offline.**
  LangChain's fake embedding produces stable but semantically random
  vectors, which makes offline retrieval meaningless. A hashing
  vectorizer is a real, classic lexical technique: deterministic across
  processes (SHA-1, not Python's salted `hash()`), no downloads, and good
  enough to prove the pipeline. It is labelled lexical everywhere.
- **Extractive fake chat model instead of canned responses.**
  `FakeListChatModel` returns pre-written strings regardless of context,
  which would make the demo dishonest. The extractive model reads the
  retrieved context out of the prompt and returns real sentences from it,
  so demo answers demonstrate grounding and citations truthfully.
- **Explicit session state instead of `RunnableWithMessageHistory`.**
  LangChain 1.x deprecates `RunnableWithMessageHistory` and
  `InMemoryChatMessageHistory` in favour of explicit state / LangGraph
  persistence. Keeping a per-session list of LangChain messages passed via
  `MessagesPlaceholder` follows current guidance and makes session
  isolation directly testable.
- **Deterministic follow-up expansion instead of LLM query condensation.**
  Offline there is no LLM to rewrite "What about its cost?" into a
  standalone query, so pronoun/short follow-ups append the previous
  question's terms for retrieval only; the model still receives the
  original question plus full history. With a real provider this is the
  first place I would add a condensation chain.
- **In-memory vector store.** Zero infrastructure, exact cosine search,
  JSON dump/load for CLI persistence. The retriever interface is the
  standard LangChain one, so FAISS/Chroma/pgvector can replace it without
  touching the chain, API, or CLI.

## Limitations

- Offline answers are extractive and retrieval is lexical (see the honest
  scope note at the top). Synonyms, paraphrases, and multi-hop reasoning
  need a real embedding model + LLM.
- The vector store is in-memory and single-process: no concurrent writers,
  no scale-out, data lost on restart unless saved via the CLI store.
  Sessions likewise live in process memory.
- Follow-up detection is a small heuristic (pronoun/reference words), not
  query understanding; unusual phrasings may retrieve poorly offline.
- PDF extraction is text-only: scanned/image PDFs yield no text and raise
  a clear error; tables and layout are not preserved.
- The evaluation set is 17 questions over 4 short sample documents —
  a smoke/regression signal, not evidence of production retrieval quality.
- No authentication or rate limiting on the API; add both before exposing
  it beyond localhost.

## Interview talking points

- **Why citations + a refusal path?** Grounding is the difference between
  a demo and a trustworthy RAG system: every claim maps to a chunk
  (file/chunk/page/score), and below-threshold retrieval produces an
  explicit "not in the documents" instead of a hallucination.
- **How do you test an LLM app without an LLM?** Make the model and
  embeddings pluggable behind LangChain interfaces, ship deterministic
  offline implementations, and test the whole pipeline — loaders,
  splitter, store, retriever, memory, API — in CI with no key and no
  network (50 tests). Provider selection is tested with mocked vendor
  constructors.
- **What breaks first at scale?** The in-memory store and in-process
  sessions. The fix is swapping `InMemoryVectorStore` for FAISS/Chroma/
  pgvector behind the same retriever interface and moving sessions to
  Redis/Postgres — no chain or API changes.
- **Chunking trade-offs:** 800/120 was chosen so a chunk holds roughly a
  paragraph of context without diluting the embedding; overlap protects
  ideas straddling boundaries. The eval harness (hit-rate@k, MRR) is how
  I would tune it on a real corpus instead of guessing.
- **LangChain version reality:** APIs moved a lot across 0.x → 1.x
  (package split, deprecated history helpers, community sunset). This
  project pins and was executed against core 1.9.8 / text-splitters 1.2.0
  / community 0.4.2, and avoids deprecated APIs deliberately.

## Tech stack

Python 3.10+ · LangChain (core, text-splitters, community) · FastAPI ·
uvicorn · pypdf · pytest · Docker · GitHub Actions

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Edla Ankit.
