"""Unit tests for arXiv, PubMed, deduplication, and ingestion pipeline."""

import tempfile
import unittest
from pathlib import Path

from backend.database.vector_store import InMemoryVectorStore
from backend.ingestion.arxiv_client import ArxivClient, parse_arxiv_feed
from backend.ingestion.deduplicator import deduplicate_papers
from backend.ingestion.pdf_processor import chunk_text
from backend.ingestion.pipeline import ingest_papers
from backend.ingestion.pubmed_client import PubMedClient, parse_pubmed_efetch, parse_pubmed_esearch
from backend.tracking import ExperimentTracker

SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v2</id>
    <published>2024-01-15T00:00:00Z</published>
    <title>Retrieval Augmented Discovery Agents</title>
    <summary>We study retrieval augmented scientific discovery with statistical verification.</summary>
    <author><name>Jane Doe</name></author>
    <category term="cs.AI" />
    <arxiv:doi>10.1000/SHARED.DOI</arxiv:doi>
    <link title="pdf" href="https://arxiv.org/pdf/2401.12345v2" type="application/pdf" />
  </entry>
</feed>
"""

SAMPLE_PUBMED_ESEARCH = '{"esearchresult":{"idlist":["38111222"]}}'

SAMPLE_PUBMED_EFETCH = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>38111222</PMID>
      <Article>
        <Journal>
          <Title>Journal of Biomedical Informatics</Title>
          <JournalIssue>
            <PubDate><Year>2024</Year><Month>02</Month></PubDate>
          </JournalIssue>
        </Journal>
        <ArticleTitle>Retrieval Augmented Discovery Agents</ArticleTitle>
        <Abstract>
          <AbstractText Label="METHODS">Controlled statistical benchmarks with confidence intervals.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author><LastName>Doe</LastName><ForeName>Jane</ForeName></Author>
        </AuthorList>
        <PublicationTypeList>
          <PublicationType>Journal Article</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">https://doi.org/10.1000/shared.doi</ArticleId>
        <ArticleId IdType="pmc">PMC10999999</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


class TestIngestion(unittest.TestCase):
    def test_parse_arxiv_feed(self) -> None:
        papers = parse_arxiv_feed(SAMPLE_ARXIV_XML)
        self.assertEqual(len(papers), 1)
        p = papers[0]
        self.assertEqual(p.paper_id, "arxiv:2401.12345")
        self.assertEqual(p.publication_status, "preprint")
        self.assertEqual(p.doi, "10.1000/shared.doi")
        self.assertEqual(p.authors, ["Jane Doe"])

    def test_parse_pubmed_responses(self) -> None:
        pmids = parse_pubmed_esearch(SAMPLE_PUBMED_ESEARCH)
        self.assertEqual(pmids, ["38111222"])
        papers = parse_pubmed_efetch(SAMPLE_PUBMED_EFETCH)
        self.assertEqual(len(papers), 1)
        p = papers[0]
        self.assertEqual(p.paper_id, "pubmed:38111222")
        self.assertEqual(p.publication_status, "peer_reviewed")
        self.assertEqual(p.doi, "10.1000/shared.doi")
        self.assertIn("METHODS:", p.abstract)

    def test_deduplication_merges_shared_doi_and_prefers_peer_reviewed(self) -> None:
        arxiv_papers = parse_arxiv_feed(SAMPLE_ARXIV_XML)
        pubmed_papers = parse_pubmed_efetch(SAMPLE_PUBMED_EFETCH)
        unique, dup_count = deduplicate_papers(arxiv_papers + pubmed_papers)
        self.assertEqual(len(unique), 1)
        self.assertEqual(dup_count, 1)
        self.assertEqual(unique[0].publication_status, "peer_reviewed")
        self.assertEqual(unique[0].arxiv_id, "2401.12345")
        self.assertEqual(unique[0].pmid, "38111222")

    def test_ingest_pipeline_end_to_end_with_mocks(self) -> None:
        arxiv = ArxivClient(min_interval_seconds=0.0, fetch_fn=lambda url, t: SAMPLE_ARXIV_XML)
        pubmed = PubMedClient(
            fetch_fn=lambda url, t: SAMPLE_PUBMED_ESEARCH if "esearch.fcgi" in url else SAMPLE_PUBMED_EFETCH
        )
        store = InMemoryVectorStore()
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = ExperimentTracker(local_fallback_dir=Path(tmpdir))
            summary = ingest_papers(
                query="retrieval augmented discovery",
                max_results_per_source=2,
                vector_store=store,
                arxiv_client=arxiv,
                pubmed_client=pubmed,
                tracker=tracker,
            )
            self.assertEqual(summary["raw_fetched"], 2)
            self.assertEqual(summary["duplicates_removed"], 1)
            self.assertEqual(summary["unique_papers"], 1)
            self.assertGreaterEqual(summary["chunks_stored"], 1)
            hits = store.search_chunks("confidence intervals", top_k=3)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].publication_status, "peer_reviewed")
            self.assertEqual(len(tracker.read_local_runs()), 1)

    def test_chunk_text_overlap(self) -> None:
        text = "word " * 300
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)
        self.assertGreater(len(chunks), 3)
        for ch in chunks:
            self.assertLessEqual(len(ch), 200)


if __name__ == "__main__":
    unittest.main()
