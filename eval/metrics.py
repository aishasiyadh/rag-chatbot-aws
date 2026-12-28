"""Evaluation metrics: pure functions, no database or network.

Retrieval is scored at the document level over the top-k chunks the LLM
actually sees. Several chunks can come from one document, so the chunk list is
collapsed to unique documents in order of first appearance before ranking.

  hit rate @k  share of answerable questions with a correct document in the top k
  MRR @k       mean of 1/rank of the first correct document (0 when missing)

Answer quality is scored per question:
  answerable    cited_correct  the answer cites at least one correct document
                false_refusal  the bot said "I don't know" although it could answer
  unanswerable  correct_refusal  the bot said "I don't know"
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from statistics import mean


def unique_docs(chunk_doc_ids: list[str]) -> list[str]:
    return list(dict.fromkeys(chunk_doc_ids))


def first_relevant_rank(ranked_docs: list[str], relevant: list[str]) -> int | None:
    """1-based rank of the first relevant document, or None if absent."""
    for rank, doc_id in enumerate(ranked_docs, start=1):
        if doc_id in relevant:
            return rank
    return None


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0


@dataclass
class RetrievalRow:
    qid: str
    category: str
    answerable: bool
    relevant: list[str]
    ranked_docs: list[str]
    similarities: list[float]

    @property
    def rank(self) -> int | None:
        return first_relevant_rank(self.ranked_docs, self.relevant)

    @property
    def top_similarity(self) -> float | None:
        return self.similarities[0] if self.similarities else None

    def to_dict(self) -> dict:
        return {**asdict(self), "rank": self.rank, "top_similarity": self.top_similarity}


@dataclass
class AnswerRow:
    qid: str
    category: str
    answerable: bool
    relevant: list[str]
    text: str
    refused: bool
    refusal_reason: str | None
    citations: list[str] = field(default_factory=list)
    unsupported_citations: list[str] = field(default_factory=list)
    model: str | None = None

    @property
    def cited_correct(self) -> bool:
        return any(c in self.relevant for c in self.citations)

    def to_dict(self) -> dict:
        return {**asdict(self), "cited_correct": self.cited_correct}


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize_retrieval(rows: list[RetrievalRow], k: int) -> dict:
    answerable = [r for r in rows if r.answerable]

    def block(subset: list[RetrievalRow]) -> dict:
        return {
            "questions": len(subset),
            "hit_rate": _rate([r.rank is not None and r.rank <= k for r in subset]),
            "mrr": round(mean(reciprocal_rank(r.rank) for r in subset), 4) if subset else None,
        }

    def sim_stats(subset: list[RetrievalRow]) -> dict:
        sims = [r.top_similarity for r in subset if r.top_similarity is not None]
        if not sims:
            return {}
        return {"mean": round(mean(sims), 4), "min": round(min(sims), 4), "max": round(max(sims), 4)}

    categories = sorted({r.category for r in answerable})
    return {
        "k": k,
        "overall": block(answerable),
        "by_category": {c: block([r for r in answerable if r.category == c]) for c in categories},
        "top_similarity": {
            "answerable": sim_stats(answerable),
            "unanswerable": sim_stats([r for r in rows if not r.answerable]),
        },
        "misses": [r.qid for r in answerable if r.rank is None],
    }


def summarize_answers(rows: list[AnswerRow]) -> dict:
    answerable = [r for r in rows if r.answerable]
    unanswerable = [r for r in rows if not r.answerable]
    models: dict[str, int] = {}
    for r in rows:
        if r.model:
            models[r.model] = models.get(r.model, 0) + 1
    return {
        "questions": len(rows),
        "citation_accuracy": _rate([r.cited_correct for r in answerable]),
        "false_refusal_rate": _rate([r.refused for r in answerable]),
        "correct_refusal_rate": _rate([r.refused for r in unanswerable]),
        "answers_with_unsupported_citations": sum(bool(r.unsupported_citations) for r in rows),
        "models": models,
        "wrong": [r.qid for r in answerable if not r.cited_correct]
                 + [r.qid for r in unanswerable if not r.refused],
    }
