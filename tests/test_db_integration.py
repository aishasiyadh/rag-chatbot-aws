"""End-to-end ingest and search against a real Postgres + pgvector.

Skipped unless TEST_DATABASE_URL points at a database you are happy to wipe
(never your Supabase project). Uses the fake embedder, so no model download.

  TEST_DATABASE_URL=postgresql://postgres:test@localhost/ragtest pytest -q
"""

import dataclasses
import os
from pathlib import Path

import pytest

from app.common.config import Settings
from app.common.db import connect, reset_schema
from app.ingest.pipeline import ingest_path
from app.query.retriever import retrieve
from tests.fakes import FakeEmbedder

DB_URL = os.environ.get("TEST_DATABASE_URL")
DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"

pytestmark = pytest.mark.skipif(not DB_URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture(scope="module")
def setup():
    settings = Settings(database_url=DB_URL, chunk_tokens=400, chunk_overlap=50)
    embedder = FakeEmbedder(settings.embedding_dim)
    conn = connect(DB_URL)
    reset_schema(conn, settings.embedding_dim)
    results = ingest_path(conn, embedder, DOCS, settings)
    yield conn, embedder, settings, results
    reset_schema(conn, settings.embedding_dim)
    conn.close()


def test_all_documents_ingested(setup):
    conn, _, _, results = setup
    assert len(results) == 227 and not any(r.skipped for r in results)
    assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 227
    chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert chunks == sum(r.chunks for r in results)


def test_reingest_skips_unchanged_documents(setup):
    conn, embedder, settings, _ = setup
    before = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    again = ingest_path(conn, embedder, DOCS, settings)
    assert all(r.skipped for r in again)
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == before


def test_changed_chunk_size_replaces_chunks(setup):
    conn, embedder, settings, _ = setup
    small = dataclasses.replace(settings, chunk_tokens=150, chunk_overlap=20)
    doc = DOCS / "manuals" / "MAN-EXT-1.md"
    [result] = ingest_path(conn, embedder, doc, small)
    assert not result.skipped and result.chunks > 1
    stored = conn.execute("SELECT count(*) FROM chunks WHERE doc_id = 'MAN-EXT-1'").fetchone()[0]
    assert stored == result.chunks
    ingest_path(conn, embedder, doc, settings)   # restore


def test_search_finds_the_right_document(setup):
    conn, embedder, _, _ = setup
    hits = retrieve(conn, embedder, "thermal overload relay bench test COMP-40", k=5)
    assert len(hits) == 5
    assert "WO-0071" in [h.doc_id for h in hits]
    sims = [h.similarity for h in hits]
    assert sims == sorted(sims, reverse=True) and all(-1 <= s <= 1 for s in sims)


def test_search_uses_hnsw_index(setup):
    conn, embedder, _, _ = setup
    q = embedder.embed_query("compressor")
    conn.execute("SET enable_seqscan = off")
    plan = "\n".join(r[0] for r in conn.execute(
        "EXPLAIN SELECT doc_id FROM chunks ORDER BY embedding <=> %s LIMIT 5", (q,)).fetchall())
    conn.execute("SET enable_seqscan = on")
    assert "chunks_embedding_hnsw" in plan


def test_ingest_meta_round_trip(setup):
    conn, _, _, _ = setup
    from app.common.db import get_meta, set_meta
    set_meta(conn, {"chunk_tokens": 400, "chunks": 303})
    set_meta(conn, {"chunks": 310})
    assert get_meta(conn) == {"chunk_tokens": "400", "chunks": "310"}


def test_retrieval_eval_runs_end_to_end(setup):
    """The real eval loop over the real question set (fake embedder, so scores are low)."""
    conn, embedder, settings, _ = setup
    from eval.metrics import summarize_retrieval
    from eval.run_eval import load_questions, run_retrieval
    rows = run_retrieval(load_questions(), lambda q, k: retrieve(conn, embedder, q, k), settings.top_k)
    summary = summarize_retrieval(rows, settings.top_k)
    assert summary["overall"]["questions"] == 25
    assert 0 < summary["overall"]["hit_rate"] <= 1
