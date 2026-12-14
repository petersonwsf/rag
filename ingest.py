"""Indexa um arquivo de texto no banco vetorial.

Uso: python ingest.py caminho/do/arquivo.txt
"""

import hashlib
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from chunking import SUPPORTED_EXTENSIONS, chunk, read_text

load_dotenv()

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Os valores padrão são os mesmos do docker-compose.yml
DATABASE_URL = os.getenv("DATABASE_URL") or (
    f"postgresql://{os.getenv('POSTGRES_USER', 'rag')}:{os.getenv('POSTGRES_PASSWORD', 'rag')}"
    f"@localhost:{os.getenv('POSTGRES_PORT', '5432')}/{os.getenv('POSTGRES_DB', 'rag')}"
)


def ingest(path):
    """Divide o arquivo, gera os embeddings e grava tudo em uma única transação."""
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"formato não suportado: use {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    raw = path.read_bytes()
    text = read_text(raw)
    if not text.strip():
        raise ValueError("o arquivo está vazio")

    file_hash = hashlib.sha256(raw).hexdigest()

    # O bloco "with" faz commit no fim, ou rollback se algo falhar
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        row = conn.execute(
            "INSERT INTO documents (filename, file_hash) VALUES (%s, %s) "
            "ON CONFLICT (file_hash) DO NOTHING RETURNING id",
            (path.name, file_hash),
        ).fetchone()

        if row is None:
            print(f"{path.name}: já estava indexado, nada a fazer")
            return 0

        model = SentenceTransformer(EMBEDDING_MODEL)
        pieces = list(chunk(text, model.tokenizer))

        # Os modelos E5 esperam o prefixo "passage: " nos documentos
        vectors = model.encode([f"passage: {piece}" for piece in pieces], normalize_embeddings=True)

        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, position, content, embedding) "
                "VALUES (%s, %s, %s, %s)",
                [(row[0], position, piece, vector)
                 for position, (piece, vector) in enumerate(zip(pieces, vectors))],
            )

    print(f"{path.name}: {len(pieces)} trecho(s) gravado(s)")
    return len(pieces)


def main():
    if len(sys.argv) != 2:
        sys.exit("Uso: python ingest.py caminho/do/arquivo.txt")

    path = Path(sys.argv[1])
    if not path.is_file():
        sys.exit(f"Arquivo não encontrado: {path}")

    try:
        ingest(path)
    except UnicodeDecodeError:
        sys.exit("Erro: o arquivo precisa estar codificado em UTF-8")
    except ValueError as error:
        sys.exit(f"Erro: {error}")


if __name__ == "__main__":
    main()
