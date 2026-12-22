"""PubMed E-utilities client returning normalized Paper records."""

from __future__ import annotations

import json
import logging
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

FetchFn = Callable[[str, float], str]


def _default_fetch(url: str, timeout: float) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AutonomousScientificDiscoveryAgent/1.0 (academic-research)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_pubmed_esearch(json_text: str) -> list[str]:
    """Extract PMIDs from an NCBI esearch JSON response."""
    data = json.loads(json_text)
    return [str(pmid).strip() for pmid in data.get("esearchresult", {}).get("idlist", []) if str(pmid).strip()]


def parse_pubmed_efetch(xml_text: str) -> list[Paper]:
    """Parse PubMed efetch XML into normalized Paper records."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid PubMed XML payload: {exc}") from exc

    papers: list[Paper] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = (article.findtext(".//MedlineCitation/PMID") or "").strip()
        title_el = article.find(".//Article/ArticleTitle")
        title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
        if not pmid or not title:
            logger.warning("Skipping malformed PubMed article missing PMID or title.")
            continue

        abstract_parts: list[str] = []
        for ab_el in article.findall(".//Article/Abstract/AbstractText"):
            label = ab_el.attrib.get("Label")
            text = " ".join("".join(ab_el.itertext()).split())
            if text:
                abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = "\n".join(abstract_parts)

        authors: list[str] = []
        for author in article.findall(".//Article/AuthorList/Author"):
            last = (author.findtext("LastName") or "").strip()
            fore = (author.findtext("ForeName") or "").strip()
            collective = (author.findtext("CollectiveName") or "").strip()
            if collective:
                authors.append(collective)
            elif last or fore:
                authors.append(f"{fore} {last}".strip())

        pub_year = (article.findtext(".//Journal/JournalIssue/PubDate/Year") or "").strip()
        pub_month = (article.findtext(".//Journal/JournalIssue/PubDate/Month") or "").strip()
        pub_day = (article.findtext(".//Journal/JournalIssue/PubDate/Day") or "").strip()
        published_at = "-".join(part for part in (pub_year, pub_month, pub_day) if part) or None

        doi: str | None = None
        pmc_id: str | None = None
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = aid.attrib.get("IdType", "").lower()
            val = (aid.text or "").strip()
            if id_type == "doi" and val:
                doi = normalize_doi(val)
            elif id_type == "pmc" and val:
                pmc_id = val

        pub_types = [
            (pt.text or "").strip().lower()
            for pt in article.findall(".//Article/PublicationTypeList/PublicationType")
            if (pt.text or "").strip()
        ]
        # Only mark peer_reviewed when it is clearly a journal article and not a preprint.
        if any("preprint" in pt for pt in pub_types):
            status = "preprint"
        elif any("journal article" in pt for pt in pub_types):
            status = "peer_reviewed"
        else:
            status = "unknown"

        pdf_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc_id}/pdf/" if pmc_id else None
        journal = (article.findtext(".//Article/Journal/Title") or "").strip()

        papers.append(
            Paper(
                paper_id=f"pubmed:{pmid}",
                source="pubmed",
                title=title,
                authors=authors,
                abstract=abstract,
                published_at=published_at,
                doi=doi,
                arxiv_id=None,
                pmid=pmid,
                publication_status=status,
                pdf_url=pdf_url,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                categories=[journal] if journal else [],
                metadata={
                    "journal": journal,
                    "pmc_id": pmc_id,
                    "publication_types": pub_types,
                },
            )
        )
    return papers


class PubMedClient:
    """Client for querying NCBI PubMed E-utilities with rate limiting and retries."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        email: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = 3,
        fetch_fn: FetchFn | None = None,
    ) -> None:
        self.base_url = (base_url or settings.pubmed_api_base).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.ncbi_api_key
        self.email = email or settings.ncbi_email
        self.timeout_seconds = timeout_seconds or settings.request_timeout_seconds
        self.min_interval_seconds = 0.12 if self.api_key else 0.4
        self.max_retries = max_retries
        self._fetch_fn = fetch_fn or _default_fetch
        self._last_request_at = 0.0

    def _respect_rate_limit(self) -> None:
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
                logger.warning("PubMed request failed (attempt %d/%d): %s", attempt + 1, self.max_retries, exc)
                if attempt < self.max_retries - 1:
                    time.sleep(backoff)
        raise RuntimeError(f"PubMed API failed after {self.max_retries} attempts: {last_error}") from last_error

    def _auth_params(self) -> dict[str, str]:
        params = {"email": self.email}
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def search(
        self,
        query: str,
        max_results: int = 10,
        retstart: int = 0,
        min_date: str | None = None,
        max_date: str | None = None,
    ) -> list[Paper]:
        if not query.strip():
            raise ValueError("PubMed search query must be non-empty")
        if max_results <= 0:
            return []

        esearch_params = {
            "db": "pubmed",
            "term": query.strip(),
            "retmax": str(max_results),
            "retstart": str(retstart),
            "retmode": "json",
            "sort": "relevance",
            **self._auth_params(),
        }
        if min_date:
            esearch_params["mindate"] = min_date
            esearch_params["datetype"] = "pdat"
        if max_date:
            esearch_params["maxdate"] = max_date
            esearch_params["datetype"] = "pdat"

        esearch_url = f"{self.base_url}/esearch.fcgi?{urllib.parse.urlencode(esearch_params)}"
        pmids = parse_pubmed_esearch(self._fetch_with_retry(esearch_url))
        if not pmids:
            return []

        efetch_params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
            "rettype": "abstract",
            **self._auth_params(),
        }
        efetch_url = f"{self.base_url}/efetch.fcgi?{urllib.parse.urlencode(efetch_params)}"
        return parse_pubmed_efetch(self._fetch_with_retry(efetch_url))
