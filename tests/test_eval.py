import json

import pytest

import eval.run_eval as run_eval
from app.common.config import Settings
from app.query.llm import LLMError
from app.query.prompt import IDK_ANSWER
from app.query.retriever import RetrievedChunk
from eval.metrics import (AnswerRow, RetrievalRow, first_relevant_rank, reciprocal_rank,
                          summarize_answers, summarize_retrieval, unique_docs)
from eval.report import render
from tests.fakes import FakeLLM

# ---------------------------------------------------------------- metrics


def test_unique_docs_keeps_first_appearance_order():
    assert unique_docs(["A", "B", "A", "C", "B"]) == ["A", "B", "C"]


def test_rank_and_reciprocal_rank():
    assert first_relevant_rank(["X", "B", "A"], ["A", "B"]) == 2   # first relevant wins
    assert first_relevant_rank(["X", "Y"], ["A"]) is None
    assert reciprocal_rank(1) == 1.0 and reciprocal_rank(4) == 0.25 and reciprocal_rank(None) == 0.0


def _rrow(qid, category, relevant, ranked, sims=(0.7,), answerable=True):
    return RetrievalRow(qid, category, answerable, relevant, ranked, list(sims))


def test_summarize_retrieval_hand_computed():
    rows = [
        _rrow("Q1", "lookup", ["A"], ["A", "B"]),               # rank 1 -> RR 1.0
        _rrow("Q2", "lookup", ["B"], ["X", "B"]),               # rank 2 -> RR 0.5
        _rrow("Q3", "manual", ["M"], ["X", "Y"]),               # miss   -> RR 0
        _rrow("Q4", "unanswerable", [], ["X"], sims=(0.5,), answerable=False),
    ]
    s = summarize_retrieval(rows, k=5)
    assert s["overall"] == {"questions": 3, "hit_rate": round(2 / 3, 4), "mrr": 0.5}
    assert s["by_category"]["lookup"] == {"questions": 2, "hit_rate": 1.0, "mrr": 0.75}
    assert s["by_category"]["manual"]["hit_rate"] == 0.0
    assert "unanswerable" not in s["by_category"]           # excluded from retrieval scores
    assert s["misses"] == ["Q3"]
    assert s["top_similarity"]["unanswerable"] == {"mean": 0.5, "min": 0.5, "max": 0.5}


def _arow(qid, answerable, relevant, refused, citations=(), unsupported=(), model="m1"):
    return AnswerRow(qid, "lookup" if answerable else "unanswerable", answerable, relevant,
                     "text", refused, "llm_declined" if refused else None,
                     list(citations), list(unsupported), model)


def test_summarize_answers_hand_computed():
    rows = [
        _arow("Q1", True, ["A"], False, ["A"]),                       # correct
        _arow("Q2", True, ["B"], False, ["C"], ["Z"]),                # wrong doc + invented
        _arow("Q3", True, ["D"], True),                               # false refusal
        _arow("U1", False, [], True, model="m2"),                     # correct refusal
        _arow("U2", False, [], False, ["A"]),                         # answered unanswerable
    ]
    s = summarize_answers(rows)
    assert s["citation_accuracy"] == round(1 / 3, 4)
    assert s["false_refusal_rate"] == round(1 / 3, 4)
    assert s["correct_refusal_rate"] == 0.5
    assert s["answers_with_unsupported_citations"] == 1
    assert s["models"] == {"m1": 4, "m2": 1}
    assert s["wrong"] == ["Q2", "Q3", "U2"]

# ---------------------------------------------------------------- runner


QUESTIONS = [
    {"id": "Q01", "question": "relay?", "category": "lookup", "answer_doc_ids": ["WO-0071"],
     "answerable": True},
    {"id": "Q02", "question": "warranty?", "category": "unanswerable", "answer_doc_ids": [],
     "answerable": False},
]
CHUNKS = [RetrievedChunk("WO-0071", 0, "a", 0.81), RetrievedChunk("WO-0071", 1, "b", 0.8),
          RetrievedChunk("MAN-COMP", 0, "c", 0.7)]


def retriever(question, k):
    return CHUNKS[:k]


def test_run_retrieval_collapses_chunks_to_documents():
    rows = run_eval.run_retrieval(QUESTIONS, retriever, k=5)
    assert rows[0].ranked_docs == ["WO-0071", "MAN-COMP"] and rows[0].rank == 1
    assert rows[0].top_similarity == 0.81


def test_caching_llm_calls_once_per_prompt(tmp_path):
    inner = FakeLLM("answer [WO-0071]")
    llm = run_eval.CachingLLM(inner, tmp_path, "model-a")
    assert llm.generate("s", "u") == "answer [WO-0071]"
    assert llm.generate("s", "u") == "answer [WO-0071]"
    assert len(inner.calls) == 1 and llm.cache_hits == 1 and llm.last_model == "fake-model"
    run_eval.CachingLLM(inner, tmp_path, "model-b").generate("s", "u")   # other model: new call
    assert len(inner.calls) == 2


class ScriptedLLM:
    """Replies per question; raises a retryable error when told to."""
    name = "scripted"

    def __init__(self, replies):
        self.replies, self.last_model = replies, None

    def generate(self, system, user):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.last_model = "m1"
        return reply


def test_run_answers_scores_each_question(tmp_path):
    llm = run_eval.CachingLLM(ScriptedLLM(["Relay [WO-0071].", IDK_ANSWER]), tmp_path, "k")
    rows, stopped = run_eval.run_answers(QUESTIONS, retriever, llm, Settings(database_url="x"),
                                         progress=lambda *_: None)
    assert stopped is None
    assert rows[0].citations == ["WO-0071"] and rows[0].cited_correct
    assert rows[1].refused and rows[1].model == "m1"


def test_run_answers_stops_on_quota_and_resumes_from_cache(tmp_path):
    settings = Settings(database_url="x")
    first = run_eval.CachingLLM(ScriptedLLM(["Relay [WO-0071].", LLMError("429", retryable=True)]),
                                tmp_path, "k")
    rows, stopped = run_eval.run_answers(QUESTIONS, retriever, first, settings, progress=lambda *_: None)
    assert len(rows) == 1 and "429" in stopped
    second = run_eval.CachingLLM(ScriptedLLM([IDK_ANSWER]), tmp_path, "k")   # only Q02 is new
    rows, stopped = run_eval.run_answers(QUESTIONS, retriever, second, settings, progress=lambda *_: None)
    assert stopped is None and len(rows) == 2
    assert second.cache_hits == 1 and second.calls_made == 1


def test_non_retryable_error_is_raised(tmp_path):
    llm = run_eval.CachingLLM(ScriptedLLM([LLMError("404 bad model")]), tmp_path, "k")
    with pytest.raises(LLMError):
        run_eval.run_answers(QUESTIONS, retriever, llm, Settings(database_url="x"),
                             progress=lambda *_: None)


def test_save_section_merges_and_drops_stale_results(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path)
    cfg = {"chunk_tokens": "400", "chunks": "303"}
    run_eval.save_section("chunk400", cfg, "retrieval", {"r": 1})
    run_eval.save_section("chunk400", cfg, "answers", {"a": 1})
    data = json.loads((tmp_path / "chunk400.json").read_text())
    assert data["retrieval"] == {"r": 1} and data["answers"] == {"a": 1}
    run_eval.save_section("chunk400", {**cfg, "chunks": "310"}, "retrieval", {"r": 2})
    data = json.loads((tmp_path / "chunk400.json").read_text())
    assert data["retrieval"] == {"r": 2} and "answers" not in data   # stale answers dropped

# ---------------------------------------------------------------- report


def test_report_renders_both_sections():
    rrows = run_eval.run_retrieval(QUESTIONS, retriever, k=5)
    arows = [_arow("Q01", True, ["WO-0071"], False, ["WO-0071"]), _arow("Q02", False, [], True)]
    result = {
        "label": "chunk400", "config": {"chunk_tokens": "400", "chunks": "303"},
        "retrieval": {"summary": summarize_retrieval(rrows, 5), "rows": [r.to_dict() for r in rrows]},
        "answers": {"llm": "m1", "summary": summarize_answers(arows),
                    "rows": [a.to_dict() for a in arows]},
    }
    md = render([result], QUESTIONS)
    assert "| chunk400 | 303 | 100% | 1.000 |" in md
    assert "## Answer quality" in md and "refused (correct)" in md and "cited WO-0071" in md


def test_write_report_from_files(tmp_path):
    """Exercises the same call main() makes: results folder + questions file -> results.md."""
    from eval.report import write_report
    rrows = run_eval.run_retrieval(QUESTIONS, retriever, k=5)
    (tmp_path / "chunk400.json").write_text(json.dumps({
        "label": "chunk400", "config": {"chunk_tokens": "400", "chunks": "303"},
        "retrieval": {"summary": summarize_retrieval(rrows, 5), "rows": [r.to_dict() for r in rrows]},
    }))
    questions_file = tmp_path / "questions.jsonl"
    questions_file.write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    out = tmp_path / "results.md"
    write_report(tmp_path, questions_file, out)
    assert "| chunk400 | 303 | 100% |" in out.read_text()


def test_console_summaries_handle_missing_question_types():
    """--limit 3 runs only answerable questions: refusal rate is None, shown as '-'."""
    answers_only = summarize_answers([_arow("Q1", True, ["A"], False, ["A"])])
    assert answers_only["correct_refusal_rate"] is None
    text = run_eval.format_answer_summary(answers_only)
    assert "Citation accuracy: 100%" in text and "Correct refusals: -" in text

    unanswerable_only = summarize_answers([_arow("U1", False, [], True)])
    assert "Citation accuracy: -" in run_eval.format_answer_summary(unanswerable_only)

    retrieval = summarize_retrieval([_rrow("Q1", "lookup", ["A"], ["A"])], k=5)
    text = run_eval.format_retrieval_summary(retrieval)
    assert "Hit rate @5: 100%   MRR @5: 1.000" in text and "unanswerable" not in text
