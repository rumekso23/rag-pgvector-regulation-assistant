-- 1. Aktifkan ekstensi pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Tabel Induk Dokumen (Tracking & Incremental Ingestion)
CREATE TABLE IF NOT EXISTS documents (
    doc_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    file_name VARCHAR(255) NOT NULL,
    file_hash CHAR(64) UNIQUE NOT NULL,
    doc_type VARCHAR(50) NOT NULL,
    entity_code VARCHAR(50),
    fiscal_year INT,
    authority_level INT DEFAULT 1,
    total_pages INT,
    ingestion_status VARCHAR(20) DEFAULT 'COMPLETED',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Tabel Potongan Teks & Vektor (Hybrid Retrieval)
CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id UUID NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    section_title VARCHAR(255),
    page_number INT NOT NULL,
    content TEXT NOT NULL,
    token_count INT,
    
    -- Dimensi 768 sesuai konfigurasi gemini-embedding-001
    embedding vector(768) NOT NULL,
    
    -- Kolom otomatis untuk Full-Text Search (Keyword)
    content_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('indonesian', coalesce(section_title, '') || ' ' || content)
    ) STORED,
    
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 4. Indeks Optimasi Pencarian
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw 
ON document_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv 
ON document_chunks USING GIN (content_tsv);

CREATE INDEX IF NOT EXISTS idx_documents_entity_year ON documents (entity_code, fiscal_year);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_metadata ON document_chunks USING GIN (metadata);