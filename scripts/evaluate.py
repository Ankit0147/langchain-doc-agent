#!/usr/bin/env python3
"""Run the retrieval evaluation against the bundled sample corpus.

Usage: PYTHONPATH=src python scripts/evaluate.py [--top-k 3]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from langchain_doc_agent.agent import DocAgent
from langchain_doc_agent.config import Settings
from langchain_doc_agent.evaluation import evaluate, load_eval_set


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", default="sample_docs")
    parser.add_argument("--eval-set", default="eval/eval_set.json")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    agent = DocAgent(Settings())
    agent.ingest_directory(args.docs)
    result = evaluate(agent, load_eval_set(args.eval_set), top_k=args.top_k)
    print(f"questions={result.questions} top_k={result.top_k}")
    print(f"hit-rate@{result.top_k}={result.hit_rate:.3f}  MRR={result.mrr:.3f}")
    for miss in result.misses:
        print(f"miss: {miss}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
