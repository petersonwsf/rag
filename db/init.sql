-- Executado automaticamente pelo PostgreSQL quando o volume do banco é criado.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id         SERIAL PRIMARY KEY,
    filename   TEXT NOT NULL,
    file_hash  TEXT NOT NULL UNIQUE, -- evita indexar o mesmo arquivo duas vezes
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          SERIAL PRIMARY KEY,
    document_id INT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    position    INT NOT NULL,          -- ordem do trecho dentro do documento
    content     TEXT NOT NULL,
    embedding   VECTOR(384) NOT NULL,  -- dimensão do modelo de embeddings
    UNIQUE (document_id, position)
);

-- Índice para a busca por distância de cosseno (operador <=>)
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
