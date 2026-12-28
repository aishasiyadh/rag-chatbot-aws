"""Checks on the synthetic dataset and the evaluation questions.

These guard the honesty of the evaluation: every answerable question must be
answerable from the documents it names, and the generator must be
deterministic so results are reproducible.
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "sample_docs"
QUESTIONS = ROOT / "eval" / "questions.jsonl"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_logs", ROOT / "scripts" / "generate_logs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up here
    spec.loader.exec_module(module)
    return module


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _front_matter(text: str) -> dict[str, str]:
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert match, "missing front matter"
    return dict(line.split(": ", 1) for line in match.group(1).splitlines())


@pytest.fixture(scope="module")
def docs() -> dict[str, str]:
    out = {}
    for path in DOCS.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        doc_id = _front_matter(text)["id"]
        assert doc_id == path.stem, f"{path} id {doc_id} does not match filename"
        assert doc_id not in out, f"duplicate id {doc_id}"
        out[doc_id] = text
    return out


@pytest.fixture(scope="module")
def questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]


def test_document_counts(docs):
    kinds = [_front_matter(t)["type"] for t in docs.values()]
    assert kinds.count("daily_log") == 91
    assert kinds.count("manual") == 5
    assert kinds.count("work_order") >= 100
    assert len(docs) >= 200


def test_every_work_order_is_listed_in_its_daily_log(docs):
    for doc_id, text in docs.items():
        meta = _front_matter(text)
        if meta["type"] == "work_order":
            log = docs[f"LOG-{meta['date']}"]
            assert f"See {doc_id}." in log, f"{doc_id} missing from LOG-{meta['date']}"


def test_generator_is_deterministic(tmp_path):
    gen = _load_generator()
    gen.generate(tmp_path / "a", seed=42)
    gen.generate(tmp_path / "b", seed=42)
    files_a = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*.md"))
    files_b = sorted(p.relative_to(tmp_path / "b") for p in (tmp_path / "b").rglob("*.md"))
    assert files_a == files_b
    for rel in files_a:
        assert (tmp_path / "a" / rel).read_text() == (tmp_path / "b" / rel).read_text()


def test_committed_docs_match_generator(tmp_path, docs):
    """data/sample_docs must be exactly what the generator produces with seed 42."""
    gen = _load_generator()
    gen.generate(tmp_path, seed=42)
    for path in tmp_path.rglob("*.md"):
        assert docs[path.stem] == path.read_text(encoding="utf-8"), f"{path.stem} is stale"


def test_question_set_shape(questions):
    assert len(questions) == 30
    assert len({q["id"] for q in questions}) == 30
    assert sum(not q["answerable"] for q in questions) == 5


def test_answerable_questions_are_grounded(questions, docs):
    for q in questions:
        if not q["answerable"]:
            assert q["answer_doc_ids"] == [] and q["evidence"] is None
            continue
        missing = [d for d in q["answer_doc_ids"] if d not in docs]
        assert not missing, f"{q['id']} names unknown docs {missing}"
        evidence = _norm(q["evidence"])
        assert any(evidence in _norm(docs[d]) for d in q["answer_doc_ids"]), (
            f"{q['id']}: evidence {q['evidence']!r} not found in {q['answer_doc_ids']}")


def test_unanswerable_questions_have_no_answer_in_corpus(docs):
    corpus = _norm(" ".join(docs.values())).lower()
    for phrase in ["warranty", "vendor", "supplier", "electricity bill", "tyres retreaded",
                   "2026-12-", "dec 2026"]:
        assert phrase not in corpus, f"corpus unexpectedly mentions {phrase!r}"
