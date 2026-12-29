"""
Generate chunks for RAG
"""


import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from app.domain.entities import Chunk, Document

load_dotenv()


DATA_DIR = Path(os.environ['DATA_DIR'])
DATABASE_URL = os.environ['DATABASE_URL']
EMB_MODEL_ID = os.environ['EMB_MODEL_ID']
CHUNK_SIZE = int(os.environ['CHUNK_SIZE'])
CHUNK_OVERLAP = int(os.environ['CHUNK_OVERLAP'])
EMB_MODEL_DIMENSIONS = int(os.environ['EMB_MODEL_DIMENSIONS'])


def load_document_chunk_pairs() -> list[tuple[Document, list[str]]]:
    pairs: list[tuple[Document, list[str]]] = []

    for path in sorted(DATA_DIR.glob('*.txt')):
        topic = path.stem.strip()
        content = path.read_text(encoding='utf-8')
        # Topic in front of every chunk: a chunk cut mid-text still says what it is about,
        # which helps both the embedding search and the LLM reading the context.
        prefix = f'Tema: {topic.replace("_", " ")}\n'

        chunk_contents = []
        for i in range(0, len(content), CHUNK_SIZE - CHUNK_OVERLAP):
            chunk_contents.append(prefix + content[i:i + CHUNK_SIZE])

            if i + CHUNK_SIZE >= len(content):
                break

        directory = str(path.relative_to(DATA_DIR))
        document = Document(topic, directory, content)

        pairs.append((document, chunk_contents))

    return pairs


def main() -> None:
    encoder = SentenceTransformer(EMB_MODEL_ID)
    pairs = load_document_chunk_pairs()
    document_count = 0
    chunk_count = 0

    with psycopg.connect(DATABASE_URL) as conn:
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
                embedding VECTOR({EMB_MODEL_DIMENSIONS}) NOT NULL,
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