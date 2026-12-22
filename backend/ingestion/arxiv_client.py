"""arXiv API client returning normalized Paper records with preprint labeling."""

from __future__ import annotations

import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Callable

from backend.ingestion.deduplicator import normalize_doi
from backend.schemas import Paper
from config import settings

logger = logging.getLogger(__name__)

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_ARXIV_VERSION_RE = re.compile(r"v\d+$")

FetchFn = Callable[[str, float], str]


def _default_fetch(url: str, timeout: float) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AutonomousScientificDiscoveryAgent/1.0 (academic-research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _extract_arxiv_id(entry_id: str) -> str:
    raw = entry_id.rstrip("/").split("/")[-1]
    return _ARXIV_VERSION_RE.sub("", raw)


def parse_arxiv_feed(xml_text: str) -> list[Paper]:
    """Parse an arXiv Atom XML response into normalized Paper objects."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid arXiv XML payload: {exc}") from exc

    papers: list[Paper] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        title = " ".join(
            (entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split()
        )
        if not entry_id or not title:
            logger.warning("Skipping malformed arXiv entry missing id or title.")
            continue

        arxiv_id = _extract_arxiv_id(entry_id)
        abstract = " ".join(
            (entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").split()
        )
        authors = [
            " ".join((author.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").split())
            for author in entry.findall("atom:author", _ATOM_NS)
        ]
        authors = [a for a in authors if a]

        published_at = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "").strip() or None
        doi_raw = entry.findtext("arxiv:doi", default="", namespaces=_ATOM_NS)
        doi = normalize_doi(doi_raw)

        categories = [
            cat.attrib["term"]
            for cat in entry.findall("atom:category", _ATOM_NS)
            if cat.attrib.get("term")
        ]

        pdf_url: str | None = None
        for link in entry.findall("atom:link", _ATOM_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        papers.append(
            Paper(
                paper_id=f"arxiv:{arxiv_id}",
                source="arxiv",
                title=title,
                authors=authors,
                abstract=abstract,
                published_at=published_at,
                doi=doi,
                arxiv_id=arxiv_id,
                pmid=None,
                publication_status="preprint",
                pdf_url=pdf_url,
                url=entry_id,
                categories=categories,
                metadata={"entry_id": entry_id, "peer_reviewed": False},
            )
        )
    return papers


class ArxivClient:
    """Client for querying arXiv with pagination, rate limiting, and retries."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        min_interval_seconds: float = 3.0,
        max_retries: int = 3,
        fetch_fn: FetchFn | None = None,
    ) -> None:
        self.base_url = base_url or settings.arxiv_api_base
        self.timeout_seconds = timeout_seconds or settings.request_timeout_seconds
        self.min_interval_seconds = min_interval_seconds
        self.max_retries = max_retries
        self._fetch_fn = fetch_fn or _default_fetch
        self._last_request_at = 0.0

    def _respect_rate_limit(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _fetch_with_retry(self, url: str) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            self._respect_rate_limit()
            try:
                payload = self._fetch_fn(url, self.timeout_seconds)
                self._last_request_at = time.monotonic()
                return payload
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._last_request_at = time.monotonic()
                last_error = exc
                backoff = min(2.0 ** attempt, 8.0)
                logger.warning("arXiv request failed (attempt %d/%d): %s", attempt + 1, self.max_retries, exc)
                if attempt < self.max_retries - 1:
                    time.sleep(backoff)
        raise RuntimeError(f"arXiv API failed after {self.max_retries} attempts: {last_error}") from last_error

    def search(
        self,
        query: str,
        max_results: int = 10,
        start: int = 0,
        category: str | None = None,
        sort_by: str = "relevance",
        sort_order: str = "descending",
        page_size: int = 25,
    ) -> list[Paper]:
        if not query.strip():
            raise ValueError("arXiv search query must be non-empty")
        if max_results <= 0:
            return []

        search_query = f"all:{query.strip()}"
        if category:
            search_query = f"({search_query}) AND cat:{category.strip()}"

        collected: list[Paper] = []
        offset = start
        while len(collected) < max_results:
            batch_size = min(page_size, max_results - len(collected))
            params = urllib.parse.urlencode(
                {
                    "search_query": search_query,
                    "start": offset,
                    "max_results": batch_size,
                    "sortBy": sort_by,
                    "sortOrder": sort_order,
                }
            )
            url = f"{self.base_url}?{params}"
            xml_text = self._fetch_with_retry(url)
            batch = parse_arxiv_feed(xml_text)
            if not batch:
                break
            collected.extend(batch)
            offset += len(batch)
            if len(batch) < batch_size:
                break
        return collected[:max_results]
