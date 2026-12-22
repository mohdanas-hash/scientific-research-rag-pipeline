"""High-level ingestion pipeline combining arXiv, PubMed, deduplication, PDF extraction, storage, and tracking."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.database.vector_store import BaseVectorStore, get_vector_store
from backend.ingestion.arxiv_client import ArxivClient
from backend.ingestion.deduplicator import deduplicate_papers
from backend.ingestion.pdf_processor import PDFProcessor
from backend.ingestion.pubmed_client import PubMedClient
from backend.schemas import DocumentChunk, Paper
from backend.tracking import ExperimentTracker

logger = logging.getLogger(__name__)


def ingest_papers(
    query: str,
    max_results_per_source: int = 10,
    sources: tuple[str, ...] = ("arxiv", "pubmed"),
    download_pdfs: bool = False,
    vector_store: BaseVectorStore | None = None,
    arxiv_client: ArxivClient | None = None,
    pubmed_client: PubMedClient | None = None,
    pdf_processor: PDFProcessor | None = None,
    tracker: ExperimentTracker | None = None,
) -> dict[str, Any]:
    """Fetch, deduplicate, chunk, embed, and store papers for a topic query."""
    start = time.monotonic()
    store = vector_store or get_vector_store()
    processor = pdf_processor or PDFProcessor()
    run_tracker = tracker or ExperimentTracker()

    raw_papers: list[Paper] = []
    source_errors: list[str] = []

    if "arxiv" in sources:
        try:
            client = arxiv_client or ArxivClient()
            raw_papers.extend(client.search(query=query, max_results=max_results_per_source))
        except Exception as exc:
            msg = f"arXiv error: {exc}"
            logger.warning(msg)
            source_errors.append(msg)

    if "pubmed" in sources:
        try:
            client = pubmed_client or PubMedClient()
            raw_papers.extend(client.search(query=query, max_results=max_results_per_source))
        except Exception as exc:
            msg = f"PubMed error: {exc}"
            logger.warning(msg)
            source_errors.append(msg)

    unique_papers, duplicates_removed = deduplicate_papers(raw_papers)

    all_chunks: list[DocumentChunk] = []
    pdfs_processed = 0
    for paper in unique_papers:
        extracted: list[DocumentChunk] = []
        if download_pdfs and paper.pdf_url:
            pdf_path = processor.download_pdf(paper.pdf_url, paper.paper_id)
            if pdf_path:
                try:
                    extracted = processor.extract_from_pdf(pdf_path, paper.paper_id)
                    if extracted:
                        pdfs_processed += 1
                except Exception as exc:
                    logger.warning("PDF extraction failed for %s: %s", paper.paper_id, exc)
        if not extracted:
            extracted = processor.chunks_from_paper_abstract(paper)
        all_chunks.extend(extracted)

    papers_stored = store.upsert_papers(unique_papers) if unique_papers else 0
    chunks_stored = store.upsert_chunks(all_chunks) if all_chunks else 0
    duration = round(time.monotonic() - start, 3)

    summary = {
        "query": query,
        "sources": list(sources),
        "raw_fetched": len(raw_papers),
        "duplicates_removed": duplicates_removed,
        "unique_papers": len(unique_papers),
        "pdfs_processed": pdfs_processed,
        "papers_stored": papers_stored,
        "chunks_stored": chunks_stored,
        "duration_seconds": duration,
        "errors": source_errors,
        "paper_ids": [p.paper_id for p in unique_papers],
    }

    run_tracker.log_ingestion_run(summary)
    return summary
