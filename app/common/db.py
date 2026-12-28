"""Postgres + pgvector: connection and schema.

Two tables:
  documents  one row per source file, with its metadata and a fingerprint
             used to skip files that have not changed since the last ingest
  chunks     the searchable pieces of each document and their embeddings

The HNSW index makes nearest-neighbour search fast. It is approximate: it
trades a small chance of missing the true closest chunk for speed that does not
grow linearly with the number of chunks.
"""

from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    doc_type     TEXT NOT NULL,
    title        TEXT NOT NULL,
    doc_date     DATE,
    machine_id   TEXT,
    source       TEXT NOT NULL,
    fingerprint  TEXT NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    chunk_index  INT  NOT NULL,
    content      TEXT NOT NULL,
    embedding    vector({dim}) NOT NULL,
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Settings of the last completed ingest (chunk size, model), so evaluation
-- runs are labelled with the configuration actually loaded.
CREATE TABLE IF NOT EXISTS ingest_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
"""


def connect(database_url: str) -> psycopg.Connection:
    """Open a connection with the vector type registered.

    autocommit=True: each statement commits on its own, and code that needs
    several statements to succeed or fail together uses `with conn.transaction()`.
    prepare_threshold=None turns off server-side prepared statements, which
    connection poolers such as Supabase's transaction pooler do not support.
    """
    conn = psycopg.connect(database_url, autocommit=True, prepare_threshold=None)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def ensure_schema(conn: psycopg.Connection, dim: int) -> None:
    with conn.transaction():
        conn.execute(SCHEMA_SQL.format(dim=int(dim)))


def reset_schema(conn: psycopg.Connection, dim: int) -> None:
    """Drop and recreate the tables (used when changing chunk size or model)."""
    with conn.transaction():
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute("DROP TABLE IF EXISTS documents")
        conn.execute("DROP TABLE IF EXISTS ingest_meta")
    ensure_schema(conn, dim)


def set_meta(conn: psycopg.Connection, values: dict[str, object]) -> None:
    with conn.transaction():
        for key, value in values.items():
            conn.execute(
                "INSERT INTO ingest_meta (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (key, str(value)),
            )


def get_meta(conn: psycopg.Connection) -> dict[str, str]:
    return dict(conn.execute("SELECT key, value FROM ingest_meta").fetchall())
