import sys
from pathlib import Path

# Allow running pytest from a fresh checkout without installing first.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from langchain_doc_agent.agent import DocAgent
from langchain_doc_agent.config import Settings

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"
EVAL_SET = Path(__file__).resolve().parent.parent / "eval" / "eval_set.json"


@pytest.fixture()
def agent() -> DocAgent:
    """Offline agent pre-loaded with the bundled sample corpus."""
    a = DocAgent(Settings())
    a.ingest_directory(SAMPLE_DOCS)
    return a


@pytest.fixture()
def empty_agent() -> DocAgent:
    return DocAgent(Settings())
