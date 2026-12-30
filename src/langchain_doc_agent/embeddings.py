"""Offline embeddings: deterministic lexical hashing vectors.

``HashingEmbeddings`` implements LangChain's ``Embeddings`` interface with
the classic *hashing vectorizer* technique: tokens are hashed (SHA-1, so
results are stable across runs and processes -- unlike Python's salted
``hash()``) into a fixed-size vector with sublinear term-frequency weights,
then L2-normalised so cosine similarity is meaningful.

Honest scope: this is **lexical** matching (shared words), not semantic
understanding. "Car" and "automobile" do not match. It exists so the whole
pipeline -- splitting, vector store, retrieval, citations, conversation --
runs and is testable offline with no API key and no model download. For
real semantic quality set ``EMBEDDING_PROVIDER=openai|mistral|ollama``.
"""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small stopword list: words that carry no topical signal would otherwise
# dominate cosine similarity between unrelated chunks.
STOPWORDS = frozenset(
    """
    a an and are as at be by for from has have how in into is it its of on or
    that the their this to was what when where which who why will with you your
    do does did can could should would i me my we our they them he she his her
    """.split()
)


def _stem(token: str) -> str:
    """Crude suffix stripping so 'reduces'/'reduce', 'chunks'/'chunk' match.

    Not a real stemmer (no Porter rules); consistency between documents and
    queries is what matters for lexical matching.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, stopword-filtered, lightly stemmed tokens."""
    return [
        _stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS
    ]


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embeddings (offline, lexical)."""

    def __init__(self, dimension: int = 512) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        counts: dict[str, int] = {}
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1
        vector = [0.0] * self.dimension
        for token, count in counts.items():
            digest = hashlib.sha1(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            # Signed hashing: collisions cancel out instead of always adding.
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
