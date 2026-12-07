-- Enable the vector extension

-- Enable the pgvector extension 
CREATE EXTENSION IF NOT EXISTS vector;


-- Table to keep track of source documents
CREATE TABLE IF NOT EXISTS doc_source (
    id SERIAL PRIMARY KEY,
    doc_slug VARCHAR(255) NOT NULL UNIQUE,
    doc_name VARCHAR(255)  NOT NULL,
    doc_meta JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Table for storing chunks and 1024-dim BGE-M3 embeddings
CREATE TABLE IF NOT EXISTS doc_chunks (
    id SERIAL PRIMARY KEY,
    doc_id INT REFERENCES doc_source(id) ON DELETE CASCADE,
    section_title VARCHAR(512),
    page_start INT,
    page_end INT,
    chunk_index INT,
    content TEXT NOT NULL,                -- Original text for UI display
    embedding_text TEXT NOT NULL,         -- Contextualized text used for embedding
    embedding VECTOR(1024)                -- BGE-M3 vector dimension
);

-- Create an HNSW index for fast vector similarity 
-- search using cosine distance vector operator (<=>)
CREATE INDEX IF NOT EXISTS idx_hnsw_doc_chunks 
ON doc_chunks 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 128);

-- full-text search index (gin (to_tsvector(...)))
-- to implement hybrid search, combining keyword/lexical 
-- search with vector similarity search

CREATE INDEX IF NOT EXISTS idx_tsv_doc_chunks 
ON doc_chunks 
USING gin (to_tsvector('english', content));


CREATE TABLE IF NOT EXISTS excel_kv (
    record_hash TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    fields JSONB NOT NULL,
    meta_data JSONB not null, 
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_excel_kv_fields_gin ON excel_kv USING GIN (fields jsonb_path_ops);


CREATE TABLE IF NOT EXISTS excel_kv_schema (
    tokens_hash     TEXT PRIMARY KEY,
    norm_field      TEXT NOT NULL,
    composite_key   TEXT NOT NULL DEFAULT '',
    data_type       TEXT NOT NULL DEFAULT 'str',
    description     TEXT NOT NULL DEFAULT '',
    tokens          JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_keys        JSONB NOT NULL DEFAULT '[]'::jsonb,
    norm_source     JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_excel_kv_schema_norm_field
    ON excel_kv_schema (norm_field);

CREATE INDEX IF NOT EXISTS idx_excel_kv_schema_tokens_gin
    ON excel_kv_schema USING GIN (tokens);

CREATE INDEX IF NOT EXISTS idx_excel_kv_schema_norm_source_gin
    ON excel_kv_schema USING GIN (norm_source);




CREATE TABLE IF NOT EXISTS excel_clean_kv (
    record_hash         TEXT PRIMARY KEY,
    raw_record_hash     TEXT NOT NULL,
    source_name         TEXT NOT NULL,
    meta_data           JSONB NOT NULL DEFAULT '{}'::jsonb,
    fields              JSONB NOT NULL DEFAULT '{}'::jsonb,
    norm_tokens         JSONB NOT NULL DEFAULT '[]'::jsonb,
    period_info         JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_excel_clean_kv_raw_record_hash
    ON excel_clean_kv (raw_record_hash);

CREATE INDEX IF NOT EXISTS idx_excel_clean_kv_source_name
    ON excel_clean_kv (source_name);

CREATE INDEX IF NOT EXISTS idx_excel_clean_kv_norm_tokens_gin
    ON excel_clean_kv USING GIN (norm_tokens);

CREATE INDEX IF NOT EXISTS idx_excel_clean_kv_period_info_gin
    ON excel_clean_kv USING GIN (period_info);