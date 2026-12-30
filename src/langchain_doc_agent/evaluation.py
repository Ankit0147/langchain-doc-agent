"""Retrieval evaluation over a small labelled question set.

Metrics: hit-rate@k (did any of the top-k chunks come from the expected
source document?) and MRR (mean reciprocal rank of the first correct
chunk). The bundled set is tiny (sample corpus), so treat the numbers as a
regression smoke signal, not a benchmark -- see README limitations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .agent import DocAgent


@dataclass(frozen=True)
class EvalResult:
    questions: int
    top_k: int
    hit_rate: float
    mrr: float
    misses: list[str]

    def as_dict(self) -> dict:
        return {
            "questions": self.questions,
            "top_k": self.top_k,
            "hit_rate_at_k": round(self.hit_rate, 4),
            "mrr": round(self.mrr, 4),
            "misses": self.misses,
        }


def load_eval_set(path: str | Path) -> list[dict[str, str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["questions"] if isinstance(data, dict) else data
    for item in items:
        if "question" not in item or "expected_source" not in item:
            raise ValueError(f"eval item missing question/expected_source: {item!r}")
    return items


def evaluate(agent: DocAgent, items: list[dict[str, str]], top_k: int = 3) -> EvalResult:
    if not items:
        raise ValueError("eval set is empty")
    hits = 0
    reciprocal_rank_sum = 0.0
    misses: list[str] = []
    for item in items:
        results = agent.retrieve(item["question"], top_k=top_k)
        rank = next(
            (
                i + 1
                for i, (doc, _score) in enumerate(results)
                if doc.metadata.get("source") == item["expected_source"]
            ),
            None,
        )
        if rank is None:
            misses.append(item["question"])
        else:
            hits += 1
            reciprocal_rank_sum += 1.0 / rank
    n = len(items)
    return EvalResult(
        questions=n,
        top_k=top_k,
        hit_rate=hits / n,
        mrr=reciprocal_rank_sum / n,
        misses=misses,
    )
