"""PostgreSQL + pgvector SQL DDL schema definitions."""

from __future__ import annotations


def build_schema_sql(embedding_dim: int = 384) -> str:
    """Return idempotent SQL DDL to initialize pgvector and all core tables."""
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    authors JSONB NOT NULL DEFAULT '[]'::jsonb,
    abstract TEXT NOT NULL DEFAULT '',
    published_at TEXT,
    doi TEXT,
    arxiv_id TEXT,
    pmid TEXT,
    publication_status TEXT NOT NULL DEFAULT 'unknown',
    pdf_url TEXT,
    url TEXT,
    categories JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_papers_source ON papers (source);
CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers (doi);
CREATE INDEX IF NOT EXISTS idx_papers_arxiv_id ON papers (arxiv_id);
CREATE INDEX IF NOT EXISTS idx_papers_pmid ON papers (pmid);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers (paper_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    element_type TEXT NOT NULL DEFAULT 'text',
    content TEXT NOT NULL,
    page_number INTEGER,
    section TEXT,
    figure_table_id TEXT,
    embedding vector({embedding_dim}),
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_paper_id ON chunks (paper_id);
CREATE INDEX IF NOT EXISTS idx_chunks_element_type ON chunks (element_type);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS experiment_results (
    experiment_id TEXT PRIMARY KEY,
    hypothesis_id TEXT,
    status TEXT NOT NULL,
    metrics JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    logs_ref TEXT,
    artifact_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
    environment JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    dataset_version TEXT NOT NULL DEFAULT 'unspecified',
    stdout TEXT NOT NULL DEFAULT '',
    stderr TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    duration_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mlflow_run_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    summary JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    experiment_id TEXT REFERENCES experiment_results (experiment_id) ON DELETE CASCADE,
    artifact_type TEXT NOT NULL,
    path TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
""".strip()
