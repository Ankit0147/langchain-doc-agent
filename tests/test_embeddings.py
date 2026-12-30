import math

import pytest
from langchain_core.embeddings import Embeddings

from langchain_doc_agent.embeddings import HashingEmbeddings, tokenize


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_is_langchain_embeddings_subclass():
    assert isinstance(HashingEmbeddings(), Embeddings)


def test_deterministic_across_instances():
    text = "Retrieval augmented generation grounds answers in documents"
    assert HashingEmbeddings().embed_query(text) == HashingEmbeddings().embed_query(text)


def test_dimension_and_normalisation():
    vector = HashingEmbeddings(dimension=128).embed_query("vector store retrieval")
    assert len(vector) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


def test_similar_text_scores_higher_than_unrelated():
    emb = HashingEmbeddings()
    query = emb.embed_query("how does chunking split documents")
    related = emb.embed_query("chunking splits long documents into smaller chunks")
    unrelated = emb.embed_query("the recipe calls for butter and flour")
    assert _cosine(query, related) > _cosine(query, unrelated)


def test_embed_documents_matches_embed_query():
    emb = HashingEmbeddings()
    texts = ["alpha beta", "gamma delta"]
    assert emb.embed_documents(texts) == [emb.embed_query(t) for t in texts]


def test_empty_text_is_zero_vector_not_crash():
    assert all(v == 0.0 for v in HashingEmbeddings().embed_query("the and of"))


def test_invalid_dimension_rejected():
    with pytest.raises(ValueError):
        HashingEmbeddings(dimension=0)


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The chunks reduce hallucinations") == ["chunk", "reduce", "hallucination"]
