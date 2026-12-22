"""Paper ingestion and PDF processing modules (Owner: Person 2)."""

from backend.ingestion.arxiv_client import ArxivClient
from backend.ingestion.deduplicator import deduplicate_papers
from backend.ingestion.pdf_processor import PDFProcessor
from backend.ingestion.pubmed_client import PubMedClient

__all__ = [
    "ArxivClient",
    "PubMedClient",
    "PDFProcessor",
    "deduplicate_papers",
]
