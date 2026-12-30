"""langchain-doc-agent: conversational document Q&A built on LangChain.

Offline by default (deterministic lexical hashing embeddings + extractive
fake chat model); OpenAI / Mistral / Ollama plug in via environment
variables. See README.md for the honest scope.
"""

from .agent import Answer, Citation, DocAgent
from .config import Settings

__all__ = ["Answer", "Citation", "DocAgent", "Settings"]
__version__ = "0.1.0"
