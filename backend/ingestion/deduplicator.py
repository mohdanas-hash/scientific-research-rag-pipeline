"""Duplicate detection and normalization helpers for Paper records."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from backend.schemas import Paper

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    cleaned = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    return cleaned or None


def normalize_title_hash(title: str) -> str:
    cleaned = _NON_ALNUM_RE.sub(" ", title.lower())
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _merge_paper_pair(primary: Paper, duplicate: Paper) -> Paper:
    """Keep the richer metadata record while preferring peer-reviewed status."""
    status = primary.publication_status
    if primary.publication_status != "peer_reviewed" and duplicate.publication_status == "peer_reviewed":
        status = "peer_reviewed"
    elif status == "unknown" and duplicate.publication_status != "unknown":
        status = duplicate.publication_status

    return Paper(
        paper_id=primary.paper_id,
        source=primary.source,
        title=primary.title,
        authors=primary.authors or duplicate.authors,
        abstract=primary.abstract if len(primary.abstract) >= len(duplicate.abstract) else duplicate.abstract,
        published_at=primary.published_at or duplicate.published_at,
        doi=normalize_doi(primary.doi) or normalize_doi(duplicate.doi),
        arxiv_id=primary.arxiv_id or duplicate.arxiv_id,
        pmid=primary.pmid or duplicate.pmid,
        publication_status=status,
        pdf_url=primary.pdf_url or duplicate.pdf_url,
        url=primary.url or duplicate.url,
        categories=sorted(set(primary.categories + duplicate.categories)),
        metadata={**duplicate.metadata, **primary.metadata},
    )


def deduplicate_papers(papers: Iterable[Paper]) -> tuple[list[Paper], int]:
    """Deduplicate papers by DOI, arXiv ID, PMID, paper_id, and normalized title hash.

    Returns (unique_papers, duplicate_count).
    """
    unique: list[Paper] = []
    seen_keys: dict[str, int] = {}
    duplicates = 0

    for paper in papers:
        keys: list[str] = [f"id:{paper.paper_id.strip().lower()}"]
        norm_doi = normalize_doi(paper.doi)
        if norm_doi:
            keys.append(f"doi:{norm_doi}")
        if paper.arxiv_id:
            keys.append(f"arxiv:{paper.arxiv_id.strip().lower()}")
        if paper.pmid:
            keys.append(f"pmid:{paper.pmid.strip().lower()}")
        keys.append(f"title:{normalize_title_hash(paper.title)}")

        matched_index: int | None = None
        for key in keys:
            if key in seen_keys:
                matched_index = seen_keys[key]
                break

        if matched_index is not None:
            duplicates += 1
            merged = _merge_paper_pair(unique[matched_index], paper)
            unique[matched_index] = merged
            for key in keys:
                seen_keys[key] = matched_index
        else:
            idx = len(unique)
            unique.append(paper)
            for key in keys:
                seen_keys[key] = idx

    return unique, duplicates
