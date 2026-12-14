"""Configuração compartilhada e consultas ao banco vetorial."""

import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Os valores padrão são os mesmos do docker-compose.yml
DATABASE_URL = os.getenv("DATABASE_URL") or (
    f"postgresql://{os.getenv('POSTGRES_USER', 'rag')}:{os.getenv('POSTGRES_PASSWORD', 'rag')}"
    f"@localhost:{os.getenv('POSTGRES_PORT', '5432')}/{os.getenv('POSTGRES_DB', 'rag')}"
)


def search(embedding, top_k=3):
    """Retorna os `top_k` trechos mais próximos como (conteúdo, arquivo, similaridade)."""
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        # <=> é a distância de cosseno; a similaridade é 1 - distância
        return conn.execute(
            "SELECT c.content, d.filename, 1 - (c.embedding <=> %s) "
            "FROM chunks c JOIN documents d ON d.id = c.document_id "
            "ORDER BY c.embedding <=> %s "
            "LIMIT %s",
            (embedding, embedding, top_k),
        ).fetchall()
