"""Offline chat model: a labelled, extractive fake.

``ExtractiveFakeChatModel`` is a real LangChain chat model (subclass of
``SimpleChatModel``) so the LCEL chain, prompt template, history handling
and output parser all run exactly as they do with a real provider. Instead
of generating text, it *extracts* the sentence from the retrieved context
that best overlaps the question and returns it with its ``[n]`` citation
marker. That makes offline demo answers meaningful and grounded -- and it
can never hallucinate text that is not in your documents.

It is not an LLM: no reasoning, no paraphrasing, no synthesis across
chunks. Set ``LLM_PROVIDER=openai|mistral|ollama`` for generated answers.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .embeddings import tokenize

_CONTEXT_RE = re.compile(r"<context>\n(.*?)\n</context>", re.DOTALL)
_CHUNK_RE = re.compile(r"\[(\d+)\] \(source: [^)]*\)\n(.*?)(?=\n\[\d+\] \(source:|\Z)", re.DOTALL)
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")

NO_CONTEXT_ANSWER = (
    "I don't have enough information in the indexed documents to answer that. "
    "Try ingesting a relevant document, or rephrasing the question."
)


_FOLLOWUP_HINTS = frozenset(
    "it its that this they them those these there then also more about".split()
)


def is_followup_question(question: str) -> bool:
    """Heuristic: pronoun/reference words signal dependence on history.

    A short but self-contained question ("What is the capital of France?")
    is NOT a follow-up; "What about its cost?" is.
    """
    words = set(re.findall(r"[a-z']+", question.lower()))
    return bool(words & _FOLLOWUP_HINTS) and len(tokenize(question)) <= 8


def _sentences(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue  # markdown heading, not answer material
        for raw in _SENTENCE_RE.findall(line):
            sentence = " ".join(raw.split()).strip(" #-*")
            if len(sentence) >= 25:
                out.append(sentence)
    return out


class ExtractiveFakeChatModel(SimpleChatModel):
    """Deterministic extractive stand-in for a real chat model (offline)."""

    max_sentences: int = 2

    @property
    def _llm_type(self) -> str:
        return "extractive-fake-offline"

    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        system_text = "\n".join(
            str(m.content) for m in messages if isinstance(m, SystemMessage)
        )
        human = [m for m in messages if isinstance(m, HumanMessage)]
        question = str(human[-1].content) if human else ""
        # Follow-ups ("what about its cost?") borrow terms from the previous
        # question so sentence scoring still has topical signal.
        if len(human) >= 2 and is_followup_question(question):
            question = f"{human[-2].content} {question}"

        match = _CONTEXT_RE.search(system_text)
        if not match:
            return NO_CONTEXT_ANSWER
        question_tokens = set(tokenize(question))
        if not question_tokens:
            return NO_CONTEXT_ANSWER

        scored: list[tuple[float, int, str]] = []
        for citation, chunk_text in _CHUNK_RE.findall(match.group(1)):
            for sentence in _sentences(chunk_text):
                overlap = len(question_tokens & set(tokenize(sentence)))
                if overlap:
                    # Prefer high overlap; slightly prefer earlier citations.
                    scored.append((overlap - 0.01 * int(citation), int(citation), sentence))
        if not scored:
            return NO_CONTEXT_ANSWER
        scored.sort(key=lambda item: item[0], reverse=True)

        picked: list[tuple[int, str]] = []
        seen: set[str] = set()
        for _score, citation, sentence in scored:
            if sentence in seen:
                continue
            seen.add(sentence)
            picked.append((citation, sentence))
            if len(picked) >= self.max_sentences:
                break
        return " ".join(f"{sentence} [{citation}]" for citation, sentence in picked)
