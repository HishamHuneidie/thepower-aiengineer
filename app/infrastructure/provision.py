"""
Generate chunks for RAG
"""


import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from app.domain.entities import Chunk, Document

load_dotenv()


def split_into_chunks(content: str, size: int, overlap: int, prefix: str = '') -> list[str]:
    """Cuts `content` into pieces of `size` characters; each one repeats the last `overlap`
    characters of the previous one. `prefix` goes in front of every piece."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f'Need size > 0 and 0 <= overlap < size (got size={size}, overlap={overlap})')

    chunks = []
    for i in range(0, len(content), size - overlap):
        chunks.append(prefix + content[i:i + size])

        # This piece already reaches the end: another one would only repeat its tail
        if i + size >= len(content):
            break

    return chunks


def load_document_chunk_pairs(data_dir: Path, size: int, overlap: int) -> list[tuple[Document, list[str]]]:
    pairs: list[tuple[Document, list[str]]] = []

    for path in sorted(data_dir.glob('*.txt')):
        topic = path.stem.strip()
        content = path.read_text(encoding='utf-8')
        if not content.strip():
            print(f'Skipped {path.name}: it is empty')
            continue

        # Topic in front of every chunk: a chunk cut mid-text still says what it is about,
        # which helps both the embedding search and the LLM reading the context.
        prefix = f'Tema: {topic.replace("_", " ")}\n'
        chunk_contents = split_into_chunks(content, size, overlap, prefix)

        directory = str(path.relative_to(data_dir))
        document = Document(topic, directory, content)

        pairs.append((document, chunk_contents))

    return pairs


def main() -> None:
    # Read here, not at import: importing this module (tests) needs no env vars and no model
    from sentence_transformers import SentenceTransformer

    data_dir = Path(os.environ['DATA_DIR'])
    database_url = os.environ['DATABASE_URL']
    emb_model_dimensions = int(os.environ['EMB_MODEL_DIMENSIONS'])

    encoder = SentenceTransformer(os.environ['EMB_MODEL_ID'])
    pairs = load_document_chunk_pairs(data_dir, int(os.environ['CHUNK_SIZE']), int(os.environ['CHUNK_OVERLAP']))
    document_count = 0
    chunk_count = 0

    with psycopg.connect(database_url) as conn:
        conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
        register_vector(conn)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS
            documents (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                topic TEXT NULL,
                path TEXT NOT NULL,
                content TEXT NOT NULL
            )
            """)

        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS
            chunks (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                content TEXT NOT NULL,
                embedding VECTOR({emb_model_dimensions}) NOT NULL,
                document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE
            )
            """)

        conn.execute('TRUNCATE documents, chunks')

        for pair in pairs:
            document = pair[0]
            chunk_contents = pair[1]
            vectors = encoder.encode(chunk_contents)
            chunks = [Chunk(chunk_content, vector, document) for chunk_content, vector in zip(chunk_contents, vectors)]

            with conn.cursor() as cursor:
                # INSERT DOCUMENT
                cursor.execute("""
                    INSERT INTO documents
                        (id, topic, path, content)
                    VALUES
                        (%s, %s, %s, %s)
                    """, (document.id, document.topic, document.path, document.content))
                document_count += 1

                # INSERT MANY CHUNKS
                cursor.executemany("""
                    INSERT INTO chunks
                        (id, content, embedding, document_id)
                    VALUES
                        (%s, %s, %s, %s)
                    """, [(chunk.id, chunk.content, chunk.embedding, chunk.document.id) for chunk in chunks])
                chunk_count += len(chunks)

    print(f'{document_count} documents were saved. {chunk_count} chunks were saved')


if __name__ == '__main__':
    main()