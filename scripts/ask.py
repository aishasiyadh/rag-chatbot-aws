"""Ask the chatbot a question from the terminal.

Usage:
  python scripts/ask.py "Why did COMP-40 keep tripping in October?"
  python scripts/ask.py --show-chunks "What is the TF oil acid number limit?"
  python scripts/ask.py --retrieve-only "power factor on 14 October"   # no LLM call
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.common.config import load_settings  # noqa: E402
from app.common.db import connect  # noqa: E402
from app.ingest.embedder import FastEmbedder  # noqa: E402
from app.query.llm import LLMError, make_llm  # noqa: E402
from app.query.rag import answer_question  # noqa: E402
from app.query.retriever import retrieve  # noqa: E402


def print_chunks(chunks) -> None:
    for rank, c in enumerate(chunks, start=1):
        first_line = c.content.splitlines()[0]
        print(f"  {rank}. {c.similarity:.3f}  {first_line[:90]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the maintenance chatbot")
    parser.add_argument("question")
    parser.add_argument("--show-chunks", action="store_true", help="list the retrieved chunks")
    parser.add_argument("--retrieve-only", action="store_true", help="skip the LLM; show retrieval")
    args = parser.parse_args()

    settings = load_settings()
    embedder = FastEmbedder(settings.embedding_model, settings.embedding_dim)

    with connect(settings.database_url) as conn:
        def retriever(question: str, k: int):
            return retrieve(conn, embedder, question, k)

        if args.retrieve_only:
            print_chunks(retriever(args.question, settings.top_k))
            return

        llm = make_llm(settings)
        try:
            answer = answer_question(args.question, retriever, llm, settings)
        except LLMError as exc:
            hint = ("The model is busy or rate-limited: try again in a minute, or set "
                    "GEMINI_FALLBACK_MODEL in .env." if exc.retryable else
                    "This will not fix itself: check the model name and API key in .env "
                    "(python scripts/list_models.py lists the models).")
            sys.exit(f"\nThe LLM call failed: {exc}\n{hint}")

    print(f"\n{answer.text}\n")
    if getattr(llm, "last_model", None):
        print(f"(answered by {llm.last_model})")
    if answer.refused:
        print(f"(refused: {answer.refusal_reason})")
    print(f"Cited: {', '.join(answer.citations) or 'none'}")
    if answer.unsupported_citations:
        print(f"WARNING, cited but not retrieved: {', '.join(answer.unsupported_citations)}")
    if args.show_chunks:
        print("Retrieved chunks (similarity):")
        print_chunks(answer.retrieved)


if __name__ == "__main__":
    main()
