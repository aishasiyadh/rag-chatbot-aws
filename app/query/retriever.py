"""Find the chunks closest in meaning to a question.

`<=>` is pgvector's cosine distance operator (0 = same direction, 2 = opposite).
Similarity is reported as 1 - distance, so 1.0 means identical meaning.
Ordering by the distance expression lets Postgres use the HNSW index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import psycopg

from app.ingest.embedder import Embedder

SEARCH_SQL = """
SELECT doc_id, chunk_index, content, 1 - (embedding <=> %(q)s) AS similarity
FROM chunks
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


@dataclass
class RetrievedChunk:
    doc_id: str
    chunk_index: int
    content: str
    similarity: float


def search(conn: psycopg.Connection, query_vector: np.ndarray, k: int) -> list[RetrievedChunk]:
    with conn.cursor() as cur:
        cur.execute(SEARCH_SQL, {"q": np.asarray(query_vector, dtype=np.float32), "k": k})
        return [RetrievedChunk(doc_id, idx, content, float(sim))
                for doc_id, idx, content, sim in cur.fetchall()]


def retrieve(conn: psycopg.Connection, embedder: Embedder, question: str, k: int) -> list[RetrievedChunk]:
    return search(conn, embedder.embed_query(question), k)
