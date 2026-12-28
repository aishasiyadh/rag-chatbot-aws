"""Answer a question: retrieve, check, generate, verify citations.

The retriever is passed in as a function, so this module needs no database:
tests give it a fake, the local script and (later) the Lambda give it the real
pgvector search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from app.common.config import Settings
from app.query.llm import LLM
from app.query.prompt import IDK_ANSWER, SYSTEM_PROMPT, build_user_prompt
from app.query.retriever import RetrievedChunk

MAX_QUESTION_CHARS = 500

# WO-0071, LOG-2026-10-14, MAN-EXT-1, MAN-COMP
DOC_ID_RE = re.compile(r"\b(?:WO-\d{4}|LOG-\d{4}-\d{2}-\d{2}|MAN-[A-Z0-9]+(?:-[A-Z0-9]+)*)\b")

Retriever = Callable[[str, int], list[RetrievedChunk]]


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    refusal_reason: str | None = None
    citations: list[str] = field(default_factory=list)              # cited and retrieved
    unsupported_citations: list[str] = field(default_factory=list)  # cited, not retrieved
    retrieved: list[RetrievedChunk] = field(default_factory=list)

    @property
    def top_similarity(self) -> float | None:
        return self.retrieved[0].similarity if self.retrieved else None


def is_refusal(text: str) -> bool:
    return text.strip().lower().startswith("i don't know") or text.strip().lower().startswith("i do not know")


def extract_citations(text: str, retrieved_ids: set[str]) -> tuple[list[str], list[str]]:
    """Split cited IDs into those backed by retrieved chunks and those that are not."""
    found = list(dict.fromkeys(DOC_ID_RE.findall(text)))   # unique, in order of appearance
    return ([d for d in found if d in retrieved_ids], [d for d in found if d not in retrieved_ids])


def answer_question(question: str, retriever: Retriever, llm: LLM, settings: Settings) -> Answer:
    question = question.strip()
    if not question:
        return Answer(question, IDK_ANSWER, refused=True, refusal_reason="empty_question")
    if len(question) > MAX_QUESTION_CHARS:
        return Answer(question, f"Please keep questions under {MAX_QUESTION_CHARS} characters.",
                      refused=True, refusal_reason="question_too_long")

    chunks = retriever(question, settings.top_k)
    if not chunks or chunks[0].similarity < settings.min_similarity:
        # Nothing relevant enough: refuse without spending an LLM call.
        return Answer(question, IDK_ANSWER, refused=True, refusal_reason="low_similarity",
                      retrieved=chunks)

    text = llm.generate(SYSTEM_PROMPT, build_user_prompt(question, chunks))
    if is_refusal(text):
        return Answer(question, IDK_ANSWER, refused=True, refusal_reason="llm_declined",
                      retrieved=chunks)

    citations, unsupported = extract_citations(text, {c.doc_id for c in chunks})
    return Answer(question, text, refused=False, citations=citations,
                  unsupported_citations=unsupported, retrieved=chunks)
