"""Ingest documents: read, chunk, embed, store.

Re-running is safe. Each document's fingerprint (a hash of its text, the chunk
settings and the embedding model) is stored; an unchanged document is skipped,
and a changed one has its old chunks replaced inside one transaction, so a
failure half-way never leaves a document with a mix of old and new chunks.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import psycopg

from app.common.config import Settings
from app.ingest.chunker import chunk_document, parse_document
from app.ingest.embedder import Embedder


@dataclass
class IngestResult:
    doc_id: str
    chunks: int
    skipped: bool


def fingerprint(text: str, settings: Settings) -> str:
    key = f"{settings.embedding_model}|{settings.chunk_tokens}|{settings.chunk_overlap}|{text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ingest_text(conn: psycopg.Connection, embedder: Embedder, text: str, source: str,
                settings: Settings) -> IngestResult:
    doc = parse_document(text, source)
    fp = fingerprint(text, settings)

    with conn.cursor() as cur:
        cur.execute("SELECT fingerprint FROM documents WHERE doc_id = %s", (doc.doc_id,))
        row = cur.fetchone()
    if row and row[0] == fp:
        return IngestResult(doc.doc_id, 0, skipped=True)

    chunks = chunk_document(doc, settings.chunk_tokens, settings.chunk_overlap)
    vectors = embedder.embed_passages([c.text for c in chunks])

    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (doc_id, doc_type, title, doc_date, machine_id, source, fingerprint)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (doc_id) DO UPDATE SET
                doc_type = EXCLUDED.doc_type, title = EXCLUDED.title,
                doc_date = EXCLUDED.doc_date, machine_id = EXCLUDED.machine_id,
                source = EXCLUDED.source, fingerprint = EXCLUDED.fingerprint,
                ingested_at = now()
            """,
            (doc.doc_id, doc.doc_type, doc.title, doc.date, doc.machine_id, source, fp),
        )
        cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc.doc_id,))
        cur.executemany(
            "INSERT INTO chunks (doc_id, chunk_index, content, embedding) VALUES (%s, %s, %s, %s)",
            [(c.doc_id, c.index, c.text, v) for c, v in zip(chunks, vectors)],
        )
    return IngestResult(doc.doc_id, len(chunks), skipped=False)


def ingest_path(conn: psycopg.Connection, embedder: Embedder, path: Path,
                settings: Settings) -> list[IngestResult]:
    files = sorted(path.rglob("*.md")) if path.is_dir() else [path]
    results = []
    for file in files:
        text = file.read_text(encoding="utf-8")
        results.append(ingest_text(conn, embedder, text, file.name, settings))
    return results
