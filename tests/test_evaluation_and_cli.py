from conftest import EVAL_SET, SAMPLE_DOCS

from langchain_doc_agent import cli
from langchain_doc_agent.evaluation import evaluate, load_eval_set


def test_eval_harness_on_sample_corpus(agent):
    items = load_eval_set(EVAL_SET)
    assert len(items) >= 15
    result = evaluate(agent, items, top_k=3)
    # Honest small-sample check: every labelled question's expected source
    # is in the top 3 on the bundled corpus with offline embeddings.
    assert result.hit_rate == 1.0
    assert result.mrr > 0.8
    assert result.misses == []


def test_eval_rejects_empty_set(agent):
    import pytest

    with pytest.raises(ValueError):
        evaluate(agent, [])


def test_cli_demo_runs(capsys):
    assert cli.main(["demo", "--docs", str(SAMPLE_DOCS)]) == 0
    out = capsys.readouterr().out
    assert "Indexed" in out
    assert "Sources:" in out
    assert "capital of France" in out
    assert "don't have enough information" in out


def test_cli_ingest_then_ask(tmp_path, capsys):
    store = str(tmp_path / "store.json")
    assert cli.main(["ingest", str(SAMPLE_DOCS), "--store", store]) == 0
    assert cli.main(
        ["ask", "What is FAISS used for?", "--store", store]
    ) == 0
    out = capsys.readouterr().out
    assert "FAISS" in out
    assert "vector-databases.md" in out


def test_cli_eval_runs(capsys):
    assert (
        cli.main(["eval", "--docs", str(SAMPLE_DOCS), "--eval-set", str(EVAL_SET)]) == 0
    )
    out = capsys.readouterr().out
    assert "hit-rate@3: 1.000" in out
