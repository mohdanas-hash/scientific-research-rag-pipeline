"""Vector store abstraction with PostgreSQL+pgvector and in-memory fallback."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any

from backend.database.connection import check_connection, get_connection, init_schema
from backend.database.embeddings import Embedder, HashingEmbedder, cosine_similarity, get_embedder
from backend.schemas import DocumentChunk, ExperimentResult, Paper, RetrievedEvidence
from config import settings

logger = logging.getLogger(__name__)


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


class BaseVectorStore(ABC):
    """Shared persistence & retrieval interface consumed by Person 1 and Streamlit UI."""

    @abstractmethod
    def upsert_papers(self, papers: list[Paper]) -> int: ...

    @abstractmethod
    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int: ...

    @abstractmethod
    def search_chunks(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        paper_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]: ...

    @abstractmethod
    def get_paper(self, paper_id: str) -> Paper | None: ...

    @abstractmethod
    def list_papers(self, limit: int = 100, source: str | None = None) -> list[Paper]: ...

    @abstractmethod
    def save_experiment_result(
        self, result: ExperimentResult, hypothesis_id: str | None = None
    ) -> None: ...

    @abstractmethod
    def list_experiment_results(self, limit: int = 50) -> list[ExperimentResult]: ...


class InMemoryVectorStore(BaseVectorStore):
    """Zero-dependency vector store with identical contract to PgVectorStore."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._papers: dict[str, Paper] = {}
        self._chunks: dict[str, DocumentChunk] = {}
        self._experiments: dict[str, ExperimentResult] = {}

    def upsert_papers(self, papers: list[Paper]) -> int:
        for paper in papers:
            self._papers[paper.paper_id] = paper
        return len(papers)

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        missing_idx = [i for i, c in enumerate(chunks) if c.embedding is None]
        if missing_idx:
            texts = [chunks[i].content for i in missing_idx]
            vectors = self.embedder.embed_texts(texts)
            for idx, vec in zip(missing_idx, vectors):
                chunks[idx].embedding = vec
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        return len(chunks)

    def search_chunks(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        paper_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        if not query.strip() or not self._chunks or top_k <= 0:
            return []
        q_vec = self.embedder.embed_query(query)
        allowed_ids = set(paper_ids) if paper_ids else None
        scored: list[tuple[float, DocumentChunk, Paper | None]] = []

        for chunk in self._chunks.values():
            if allowed_ids is not None and chunk.paper_id not in allowed_ids:
                continue
            paper = self._papers.get(chunk.paper_id)
            if source and (paper is None or paper.source != source):
                continue
            score = cosine_similarity(q_vec, chunk.embedding or [])
            scored.append((score, chunk, paper))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[RetrievedEvidence] = []
        for score, chunk, paper in scored[:top_k]:
            results.append(
                RetrievedEvidence(
                    chunk_id=chunk.chunk_id,
                    paper_id=chunk.paper_id,
                    title=paper.title if paper else chunk.paper_id,
                    source=paper.source if paper else "manual",
                    publication_status=paper.publication_status if paper else "unknown",
                    content=chunk.content,
                    score=round(float(score), 6),
                    page_number=chunk.page_number,
                    section=chunk.section,
                    figure_table_id=chunk.figure_table_id,
                    doi=paper.doi if paper else None,
                    arxiv_id=paper.arxiv_id if paper else None,
                    pmid=paper.pmid if paper else None,
                    url=paper.url if paper else None,
                )
            )
        return results

    def get_paper(self, paper_id: str) -> Paper | None:
        return self._papers.get(paper_id)

    def list_papers(self, limit: int = 100, source: str | None = None) -> list[Paper]:
        papers = list(self._papers.values())
        if source:
            papers = [p for p in papers if p.source == source]
        return papers[:limit]

    def save_experiment_result(
        self, result: ExperimentResult, hypothesis_id: str | None = None
    ) -> None:
        self._experiments[result.experiment_id] = result

    def list_experiment_results(self, limit: int = 50) -> list[ExperimentResult]:
        return list(reversed(list(self._experiments.values())))[:limit]


class PgVectorStore(BaseVectorStore):
    """PostgreSQL + pgvector production store."""

    def __init__(
        self,
        database_url: str | None = None,
        embedder: Embedder | None = None,
        auto_init_schema: bool = True,
    ) -> None:
        self.database_url = database_url or settings.database_url
        self.embedder = embedder or get_embedder()
        if auto_init_schema:
            init_schema(self.database_url, embedding_dim=self.embedder.dim)

    def upsert_papers(self, papers: list[Paper]) -> int:
        if not papers:
            return 0
        sql = """
        INSERT INTO papers (
            paper_id, source, title, authors, abstract, published_at,
            doi, arxiv_id, pmid, publication_status, pdf_url, url,
            categories, metadata, updated_at
        ) VALUES (
            %s, %s, %s, %s::jsonb, %s, %s,
            %s, %s, %s, %s, %s, %s,
            %s::jsonb, %s::jsonb, NOW()
        )
        ON CONFLICT (paper_id) DO UPDATE SET
            title = EXCLUDED.title,
            authors = EXCLUDED.authors,
            abstract = EXCLUDED.abstract,
            published_at = COALESCE(EXCLUDED.published_at, papers.published_at),
            doi = COALESCE(EXCLUDED.doi, papers.doi),
            arxiv_id = COALESCE(EXCLUDED.arxiv_id, papers.arxiv_id),
            pmid = COALESCE(EXCLUDED.pmid, papers.pmid),
            publication_status = EXCLUDED.publication_status,
            pdf_url = COALESCE(EXCLUDED.pdf_url, papers.pdf_url),
            url = COALESCE(EXCLUDED.url, papers.url),
            categories = EXCLUDED.categories,
            metadata = EXCLUDED.metadata,
            updated_at = NOW();
        """
        with get_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                for p in papers:
                    cur.execute(
                        sql,
                        (
                            p.paper_id,
                            p.source,
                            p.title,
                            json.dumps(p.authors),
                            p.abstract,
                            p.published_at,
                            p.doi,
                            p.arxiv_id,
                            p.pmid,
                            p.publication_status,
                            p.pdf_url,
                            p.url,
                            json.dumps(p.categories),
                            json.dumps(p.metadata),
                        ),
                    )
            conn.commit()
        return len(papers)

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        missing_idx = [i for i, c in enumerate(chunks) if c.embedding is None]
        if missing_idx:
            texts = [chunks[i].content for i in missing_idx]
            vectors = self.embedder.embed_texts(texts)
            for idx, vec in zip(missing_idx, vectors):
                chunks[idx].embedding = vec

        sql = """
        INSERT INTO chunks (
            chunk_id, paper_id, chunk_index, element_type, content,
            page_number, section, figure_table_id, embedding, metadata
        ) VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s::vector, %s::jsonb
        )
        ON CONFLICT (chunk_id) DO UPDATE SET
            content = EXCLUDED.content,
            page_number = EXCLUDED.page_number,
            section = EXCLUDED.section,
            figure_table_id = EXCLUDED.figure_table_id,
            embedding = EXCLUDED.embedding,
            metadata = EXCLUDED.metadata;
        """
        with get_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                for c in chunks:
                    cur.execute(
                        sql,
                        (
                            c.chunk_id,
                            c.paper_id,
                            c.chunk_index,
                            c.element_type,
                            c.content,
                            c.page_number,
                            c.section,
                            c.figure_table_id,
                            _vector_literal(c.embedding or []),
                            json.dumps(c.metadata),
                        ),
                    )
            conn.commit()
        return len(chunks)

    def search_chunks(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        paper_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        if not query.strip() or top_k <= 0:
            return []
        q_literal = _vector_literal(self.embedder.embed_query(query))
        clauses: list[str] = ["c.embedding IS NOT NULL"]
        params: list[Any] = [q_literal]

        if source:
            clauses.append("p.source = %s")
            params.append(source)
        if paper_ids:
            clauses.append("c.paper_id = ANY(%s)")
            params.append(paper_ids)

        where_sql = " AND ".join(clauses)
        params.append(q_literal)
        params.append(top_k)

        sql = f"""
        SELECT
            c.chunk_id, c.paper_id, p.title, p.source, p.publication_status,
            c.content, (1 - (c.embedding <=> %s::vector)) AS score,
            c.page_number, c.section, c.figure_table_id,
            p.doi, p.arxiv_id, p.pmid, p.url
        FROM chunks c
        JOIN papers p ON p.paper_id = c.paper_id
        WHERE {where_sql}
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s;
        """
        rows: list[RetrievedEvidence] = []
        with get_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                for r in cur.fetchall():
                    rows.append(
                        RetrievedEvidence(
                            chunk_id=r[0],
                            paper_id=r[1],
                            title=r[2],
                            source=r[3],
                            publication_status=r[4],
                            content=r[5],
                            score=round(float(r[6]), 6),
                            page_number=r[7],
                            section=r[8],
                            figure_table_id=r[9],
                            doi=r[10],
                            arxiv_id=r[11],
                            pmid=r[12],
                            url=r[13],
                        )
                    )
        return rows

    def _row_to_paper(self, r: Any) -> Paper:
        return Paper(
            paper_id=r[0],
            source=r[1],
            title=r[2],
            authors=r[3] or [],
            abstract=r[4] or "",
            published_at=r[5],
            doi=r[6],
            arxiv_id=r[7],
            pmid=r[8],
            publication_status=r[9],
            pdf_url=r[10],
            url=r[11],
            categories=r[12] or [],
            metadata=r[13] or {},
        )

    def get_paper(self, paper_id: str) -> Paper | None:
        sql = """
        SELECT paper_id, source, title, authors, abstract, published_at,
               doi, arxiv_id, pmid, publication_status, pdf_url, url,
               categories, metadata
        FROM papers WHERE paper_id = %s;
        """
        with get_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (paper_id,))
                row = cur.fetchone()
        return self._row_to_paper(row) if row else None

    def list_papers(self, limit: int = 100, source: str | None = None) -> list[Paper]:
        params: list[Any] = []
        where = ""
        if source:
            where = "WHERE source = %s"
            params.append(source)
        params.append(limit)
        sql = f"""
        SELECT paper_id, source, title, authors, abstract, published_at,
               doi, arxiv_id, pmid, publication_status, pdf_url, url,
               categories, metadata
        FROM papers {where}
        ORDER BY updated_at DESC
        LIMIT %s;
        """
        with get_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [self._row_to_paper(r) for r in rows]

    def save_experiment_result(
        self, result: ExperimentResult, hypothesis_id: str | None = None
    ) -> None:
        sql = """
        INSERT INTO experiment_results (
            experiment_id, hypothesis_id, status, metrics, logs_ref,
            artifact_refs, environment, dataset_version, stdout, stderr,
            error_message, duration_seconds, mlflow_run_id
        ) VALUES (
            %s, %s, %s, %s::jsonb, %s,
            %s::jsonb, %s::jsonb, %s, %s, %s,
            %s, %s, %s
        )
        ON CONFLICT (experiment_id) DO UPDATE SET
            status = EXCLUDED.status,
            metrics = EXCLUDED.metrics,
            logs_ref = EXCLUDED.logs_ref,
            artifact_refs = EXCLUDED.artifact_refs,
            stdout = EXCLUDED.stdout,
            stderr = EXCLUDED.stderr,
            error_message = EXCLUDED.error_message,
            duration_seconds = EXCLUDED.duration_seconds,
            mlflow_run_id = EXCLUDED.mlflow_run_id;
        """
        with get_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        result.experiment_id,
                        hypothesis_id,
                        result.status,
                        json.dumps(result.metrics),
                        result.logs_ref,
                        json.dumps(result.artifact_refs),
                        json.dumps(result.environment),
                        result.dataset_version,
                        result.stdout,
                        result.stderr,
                        result.error_message,
                        result.duration_seconds,
                        result.mlflow_run_id,
                    ),
                )
            conn.commit()

    def list_experiment_results(self, limit: int = 50) -> list[ExperimentResult]:
        sql = """
        SELECT experiment_id, status, metrics, logs_ref, artifact_refs,
               environment, dataset_version, stdout, stderr, error_message,
               duration_seconds, mlflow_run_id, created_at
        FROM experiment_results
        ORDER BY created_at DESC
        LIMIT %s;
        """
        with get_connection(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (limit,))
                rows = cur.fetchall()
        return [
            ExperimentResult(
                experiment_id=r[0],
                status=r[1],
                metrics=r[2] or {},
                logs_ref=r[3],
                artifact_refs=r[4] or [],
                environment=r[5] or {},
                dataset_version=r[6] or "unspecified",
                stdout=r[7] or "",
                stderr=r[8] or "",
                error_message=r[9],
                duration_seconds=float(r[10] or 0.0),
                mlflow_run_id=r[11],
                created_at=r[12].isoformat() if r[12] else "",
            )
            for r in rows
        ]


def get_vector_store(prefer_postgres: bool = True) -> BaseVectorStore:
    """Return PgVectorStore when Postgres is reachable, otherwise InMemoryVectorStore."""
    if prefer_postgres and check_connection():
        return PgVectorStore()
    logger.info("PostgreSQL unavailable; using InMemoryVectorStore fallback.")
    return InMemoryVectorStore(embedder=get_embedder())
