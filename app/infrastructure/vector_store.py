"""
RAG search: turns a question into an embedding and finds the closest chunks in PGVector
"""

import os
from functools import cache

from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from app.infrastructure.connection import connect

load_dotenv()

EMB_MODEL_ID = os.getenv('EMB_MODEL_ID')

_vector_registered = False


@cache
def get_encoder():
    """Loads the embedding model once, on first use (same model provision used to store the chunks)"""
    # Imported here so importing this module stays light (tests, app start-up)
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMB_MODEL_ID)


def search_chunks(question: str, limit: int, max_distance: float) -> list[dict]:
    """Returns up to `limit` chunks with cosine distance <= `max_distance`, closest first.
    Each item: {'content', 'path', 'distance'}"""
    global _vector_registered
    conn = connect()

    if not _vector_registered:
        register_vector(conn)  # lets psycopg send numpy vectors as pgvector values
        _vector_registered = True

    embedding = get_encoder().encode(question)

    return conn.execute("""
        SELECT c.content, d.path, c.embedding <=> %(emb)s AS distance
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.embedding <=> %(emb)s <= %(max_distance)s
        ORDER BY distance
        LIMIT %(limit)s
        """, {'emb': embedding, 'max_distance': max_distance, 'limit': limit}).fetchall()
