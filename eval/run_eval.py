"""Run the evaluation against the documents currently loaded in pgvector.

Usage:
  python eval/run_eval.py retrieval            # free: no LLM calls
  python eval/run_eval.py answers              # 30 LLM calls, cached and resumable
  python eval/run_eval.py answers --limit 3    # quick trial, results not saved
  python eval/run_eval.py report               # rebuild eval/results.md only

Results are saved per configuration (for example eval/results/chunk400.json),
named after the chunk size recorded by the last ingest, and eval/results.md is
rebuilt after every run.

LLM answers are cached in eval/.cache/answers/, keyed by the model settings and
the exact prompt (question plus retrieved chunks). Re-running never pays twice
for the same prompt, and if the free-tier quota runs out part-way, running the
command again later continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.common.config import REPO_ROOT, Settings  # noqa: E402
from app.query.llm import LLM, LLMError  # noqa: E402
from app.query.rag import Retriever, answer_question  # noqa: E402
from eval.metrics import (AnswerRow, RetrievalRow, summarize_answers,  # noqa: E402
                          summarize_retrieval, unique_docs)
from eval.report import num, pct, write_report  # noqa: E402

EVAL_DIR = REPO_ROOT / "eval"
QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
CACHE_DIR = EVAL_DIR / ".cache" / "answers"
REPORT = EVAL_DIR / "results.md"


class CachingLLM:
    """Wraps an LLM: answers are read from disk when the same prompt was seen before."""

    def __init__(self, llm: LLM, cache_dir: Path, key_prefix: str, delay: float = 0.0):
        self.llm, self.cache_dir, self.key_prefix, self.delay = llm, cache_dir, key_prefix, delay
        self.name = f"cached {llm.name}"
        self.last_model: str | None = None
        self.calls_made = 0
        self.cache_hits = 0
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, system: str, user: str) -> Path:
        key = hashlib.sha256(f"{self.key_prefix}\n{system}\n{user}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.json"

    def generate(self, system: str, user: str) -> str:
        path = self._path(system, user)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.cache_hits += 1
            self.last_model = data.get("model")
            return data["text"]
        if self.calls_made and self.delay:
            time.sleep(self.delay)          # stay under free-tier requests per minute
        text = self.llm.generate(system, user)
        self.calls_made += 1
        self.last_model = getattr(self.llm, "last_model", None)
        path.write_text(json.dumps({"text": text, "model": self.last_model}), encoding="utf-8")
        return text


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_retrieval(questions: list[dict], retriever: Retriever, k: int) -> list[RetrievalRow]:
    rows = []
    for q in questions:
        chunks = retriever(q["question"], k)
        rows.append(RetrievalRow(
            qid=q["id"], category=q["category"], answerable=q["answerable"],
            relevant=q["answer_doc_ids"],
            ranked_docs=unique_docs([c.doc_id for c in chunks]),
            similarities=[round(c.similarity, 4) for c in chunks],
        ))
    return rows


def run_answers(questions: list[dict], retriever: Retriever, llm: CachingLLM,
                settings: Settings, progress=print) -> tuple[list[AnswerRow], str | None]:
    """Returns the rows and, if the run had to stop early, the reason."""
    rows = []
    for i, q in enumerate(questions, start=1):
        llm.last_model = None
        try:
            ans = answer_question(q["question"], retriever, llm, settings)
        except LLMError as exc:
            if exc.retryable:
                return rows, str(exc)
            raise
        rows.append(AnswerRow(
            qid=q["id"], category=q["category"], answerable=q["answerable"],
            relevant=q["answer_doc_ids"], text=ans.text, refused=ans.refused,
            refusal_reason=ans.refusal_reason, citations=ans.citations,
            unsupported_citations=ans.unsupported_citations, model=llm.last_model,
        ))
        mark = "refused" if ans.refused else ", ".join(ans.citations) or "no citations"
        progress(f"  {i:2d}/{len(questions)} {q['id']}: {mark}")
    return rows, None


def save_section(label: str, config: dict, section: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{label}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if data.get("config") != config:      # documents were re-ingested: older sections are stale
        data = {}
    data.update({"label": label, "config": config, section: payload})
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def format_retrieval_summary(summary: dict) -> str:
    k, o = summary["k"], summary["overall"]
    lines = [f"Hit rate @{k}: {pct(o['hit_rate'])}   MRR @{k}: {num(o['mrr'])}"]
    for cat, s in summary["by_category"].items():
        lines.append(f"  {cat:10s} hit rate {pct(s['hit_rate'])}  MRR {num(s['mrr'])}  ({s['questions']} q)")
    for group, st in summary["top_similarity"].items():
        if st:
            lines.append(f"Top similarity, {group}: mean {num(st['mean'])} "
                         f"(min {num(st['min'])}, max {num(st['max'])})")
    if summary["misses"]:
        lines.append(f"Missed (no correct doc in top {k}): {', '.join(summary['misses'])}")
    return "\n".join(lines)


def format_answer_summary(summary: dict) -> str:
    """Rates are None when the questions run include no question of that kind
    (for example --limit 3 includes no unanswerable question); shown as '-'."""
    lines = [f"Citation accuracy: {pct(summary['citation_accuracy'])}   "
             f"False refusals: {pct(summary['false_refusal_rate'])}   "
             f"Correct refusals: {pct(summary['correct_refusal_rate'])}   "
             f"Invented citations: {summary['answers_with_unsupported_citations']}"]
    if summary["wrong"]:
        lines.append(f"Needs a look: {', '.join(summary['wrong'])}")
    return "\n".join(lines)


def llm_description(settings: Settings) -> str:
    if settings.llm_provider == "gemini":
        fallback = f" (fallback {settings.gemini_fallback_model})" if settings.gemini_fallback_model else ""
        return f"{settings.gemini_model}{fallback}"
    return f"{settings.llm_provider}:{settings.openrouter_model}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers")
    parser.add_argument("mode", choices=["retrieval", "answers", "report"])
    parser.add_argument("--delay", type=float, default=6.0,
                        help="seconds between LLM calls (default 6, about 10 per minute)")
    parser.add_argument("--limit", type=int, help="only the first N questions; results not saved")
    args = parser.parse_args()

    if args.mode == "report":
        write_report(RESULTS_DIR, QUESTIONS, REPORT)
        print(f"Wrote {REPORT}")
        return

    from app.common.config import load_settings
    from app.common.db import connect, get_meta
    from app.ingest.embedder import FastEmbedder
    from app.query.llm import make_llm
    from app.query.retriever import retrieve

    settings = load_settings()
    questions = load_questions()
    if args.limit:
        questions = questions[: args.limit]

    embedder = FastEmbedder(settings.embedding_model, settings.embedding_dim)
    with connect(settings.database_url) as conn:
        meta = get_meta(conn)
        if "chunk_tokens" not in meta:
            sys.exit("The database does not record which chunk size is loaded. Run "
                     "`python scripts/ingest_local.py` once (unchanged documents are skipped).")
        config = {**meta, "top_k": str(settings.top_k), "min_similarity": str(settings.min_similarity)}
        label = f"chunk{meta['chunk_tokens']}"

        def retriever(question: str, k: int):
            return retrieve(conn, embedder, question, k)

        print(f"Evaluating {label}: {meta.get('chunks')} chunks, top_k={settings.top_k}, "
              f"{len(questions)} questions")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        if args.mode == "retrieval":
            rows = run_retrieval(questions, retriever, settings.top_k)
            summary = summarize_retrieval(rows, settings.top_k)
            print(format_retrieval_summary(summary))
            payload = {"run_at": now, "summary": summary, "rows": [r.to_dict() for r in rows]}

        else:
            desc = llm_description(settings)
            llm = CachingLLM(make_llm(settings), CACHE_DIR, desc, delay=args.delay)
            print(f"LLM: {desc}. Cached answers are reused; new calls are {args.delay:.0f}s apart.")
            rows, stopped = run_answers(questions, retriever, llm, settings)
            print(f"LLM calls made: {llm.calls_made}, answers from cache: {llm.cache_hits}")
            if stopped:
                sys.exit(f"\nStopped after {len(rows)} of {len(questions)} questions: {stopped}\n"
                         "Answers so far are cached. Run the same command again later to continue.")
            summary = summarize_answers(rows)
            print(format_answer_summary(summary))
            payload = {"run_at": now, "llm": desc, "summary": summary,
                       "rows": [r.to_dict() for r in rows]}

    if args.limit:
        print("(--limit used: results not saved)")
        return
    path = save_section(label, config, args.mode, payload)
    write_report(RESULTS_DIR, QUESTIONS, REPORT)
    print(f"Saved {path.relative_to(REPO_ROOT)} and updated {REPORT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
