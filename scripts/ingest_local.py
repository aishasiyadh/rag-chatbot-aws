"""Load documents into Postgres + pgvector from your laptop.

Usage:
  python scripts/ingest_local.py                       # ingest data/sample_docs
  python scripts/ingest_local.py --reset               # drop tables first
  python scripts/ingest_local.py --chunk-tokens 250    # try another chunk size

Changing the chunk size changes every document's fingerprint, so all documents
are re-chunked and re-embedded automatically.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.common.config import REPO_ROOT, load_settings  # noqa: E402
from app.common.db import connect, ensure_schema, reset_schema, set_meta  # noqa: E402
from app.ingest.embedder import FastEmbedder  # noqa: E402
from app.ingest.pipeline import ingest_path  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest markdown documents into pgvector")
    parser.add_argument("--path", type=Path, default=REPO_ROOT / "data" / "sample_docs")
    parser.add_argument("--reset", action="store_true", help="drop and recreate the tables first")
    parser.add_argument("--chunk-tokens", type=int, help="override CHUNK_TOKENS")
    parser.add_argument("--chunk-overlap", type=int, help="override CHUNK_OVERLAP")
    args = parser.parse_args()

    settings = load_settings()
    overrides = {k: v for k, v in {"chunk_tokens": args.chunk_tokens,
                                   "chunk_overlap": args.chunk_overlap}.items() if v is not None}
    settings = dataclasses.replace(settings, **overrides)

    print(f"Loading embedding model {settings.embedding_model} (first run downloads it)...")
    embedder = FastEmbedder(settings.embedding_model, settings.embedding_dim)

    with connect(settings.database_url) as conn:
        if args.reset:
            reset_schema(conn, settings.embedding_dim)
        else:
            ensure_schema(conn, settings.embedding_dim)

        start = time.perf_counter()
        results = ingest_path(conn, embedder, args.path, settings)
        elapsed = time.perf_counter() - start

        total_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        set_meta(conn, {"chunk_tokens": settings.chunk_tokens,
                        "chunk_overlap": settings.chunk_overlap,
                        "embedding_model": settings.embedding_model,
                        "documents": len(results), "chunks": total_chunks})

    new = [r for r in results if not r.skipped]
    print(f"Chunk size {settings.chunk_tokens} tokens, overlap {settings.chunk_overlap}")
    print(f"Processed {len(results)} documents in {elapsed:.1f}s: "
          f"{len(new)} ingested ({sum(r.chunks for r in new)} chunks), "
          f"{len(results) - len(new)} unchanged and skipped")
    print(f"Database now holds {total_chunks} chunks")


if __name__ == "__main__":
    main()
