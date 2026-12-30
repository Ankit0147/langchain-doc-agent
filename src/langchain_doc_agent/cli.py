"""Command-line interface.

    python -m langchain_doc_agent demo                 # offline demo Q&A
    python -m langchain_doc_agent ingest docs/ notes.pdf
    python -m langchain_doc_agent ask "What is RAG?"
    python -m langchain_doc_agent chat                 # interactive, with memory
    python -m langchain_doc_agent eval                 # retrieval hit-rate/MRR

``ingest`` persists the vector store to ``--store`` (default from
``STORE_PATH``) so a later ``ask``/``chat`` process can load it. ``demo``
and ``eval`` always run against the bundled sample docs, offline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import loaders
from .agent import Answer, DocAgent
from .config import Settings
from .evaluation import evaluate, load_eval_set

DEMO_QUESTIONS = [
    "What does LangChain provide for building LLM applications?",
    "How does retrieval-augmented generation reduce hallucinations?",
    "What about its cost compared with fine-tuning?",  # follow-up: uses history
    "Which vector database should I pick for a small prototype?",
    "What is the capital of France?",  # not in the docs: must say so
]


def _print_answer(result: Answer) -> None:
    print(f"A: {result.answer}")
    if result.sources:
        print("Sources:")
        for s in result.sources:
            page = f", page {s.page}" if s.page else ""
            print(f"  [{s.marker}] {s.source}{page}, chunk {s.chunk} (score {s.score:.3f})")
    print()


def _agent_with_store(settings: Settings, store: str, *, required: bool) -> DocAgent:
    agent = DocAgent(settings)
    path = Path(store)
    if path.is_file():
        agent.load_store(path)
    elif required:
        print(
            f"No saved store at {store}. Run `ingest` first, or use `demo`.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return agent


def cmd_demo(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    agent = DocAgent(settings)
    chunks = agent.ingest_directory(args.docs)
    print(
        f"Indexed {chunks} chunk(s) from {len(agent.sources)} sample document(s) "
        f"in {args.docs}/"
    )
    print(
        f"Providers: llm={settings.llm_provider} embeddings={settings.embedding_provider} "
        "(offline defaults: lexical hashing embeddings + extractive fake LLM)\n"
    )
    for question in DEMO_QUESTIONS:
        print(f"Q: {question}")
        _print_answer(agent.ask(question, session_id="demo"))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    agent = _agent_with_store(settings, args.store, required=False)
    total = 0
    for raw in args.paths:
        path = Path(raw)
        try:
            added = (
                agent.ingest_directory(path) if path.is_dir() else agent.ingest_file(path)
            )
        except loaders.LoaderError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"{raw}: {added} chunk(s)")
        total += added
    agent.save_store(args.store)
    print(f"Saved {agent.chunk_count} chunk(s) total to {args.store}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    agent = _agent_with_store(settings, args.store, required=True)
    print(f"Q: {args.question}")
    _print_answer(
        agent.ask(args.question, session_id=args.session, top_k=args.top_k)
    )
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    agent = _agent_with_store(settings, args.store, required=False)
    if agent.chunk_count == 0 and Path(args.docs).is_dir():
        agent.ingest_directory(args.docs)
        print(f"(no saved store; indexed sample docs from {args.docs}/)")
    print("Chat with your documents. Empty line or Ctrl-D to exit.\n")
    while True:
        try:
            question = input("Q: ").strip()
        except EOFError:
            print()
            return 0
        if not question:
            return 0
        _print_answer(agent.ask(question, session_id=args.session))


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    agent = DocAgent(settings)
    agent.ingest_directory(args.docs)
    result = evaluate(agent, load_eval_set(args.eval_set), top_k=args.top_k)
    print(
        f"Retrieval eval on {result.questions} labelled questions "
        f"(sample corpus, top_k={result.top_k}):"
    )
    print(f"  hit-rate@{result.top_k}: {result.hit_rate:.3f}")
    print(f"  MRR:          {result.mrr:.3f}")
    for miss in result.misses:
        print(f"  miss: {miss}")
    print("Small sample corpus: a regression signal, not a benchmark.")
    return 0


def main(argv: list[str] | None = None) -> int:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        prog="langchain-doc-agent",
        description="Conversational document Q&A with LangChain (offline by default).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="offline demo over the sample docs")
    p.add_argument("--docs", default=settings.docs_dir)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("ingest", help="ingest files/directories into the saved store")
    p.add_argument("paths", nargs="+")
    p.add_argument("--store", default=settings.store_path)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask one question against the saved store")
    p.add_argument("question")
    p.add_argument("--store", default=settings.store_path)
    p.add_argument("--session", default="cli")
    p.add_argument("--top-k", type=int, default=None)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="interactive chat with session memory")
    p.add_argument("--store", default=settings.store_path)
    p.add_argument("--docs", default=settings.docs_dir)
    p.add_argument("--session", default="cli")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="retrieval hit-rate/MRR on the labelled set")
    p.add_argument("--docs", default=settings.docs_dir)
    p.add_argument("--eval-set", default="eval/eval_set.json")
    p.add_argument("--top-k", type=int, default=3)
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
