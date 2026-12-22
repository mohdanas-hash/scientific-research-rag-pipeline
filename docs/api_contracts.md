# API & Schema Integration Contracts

> Status: **v1.0** — Shared contract between **Person 1 (AI Research Lead)** and **Person 2 (Engineering Lead)**.
> Any breaking change must be coordinated and updated in this file in the same Pull Request.

All schemas are implemented as typed dataclasses in [`backend/schemas.py`](../backend/schemas.py) with both `to_dict()` / `from_dict()` and Pydantic-style `model_dump()` / `model_validate()` helpers.

## 1. Contract Ownership Summary

| Schema | Owner | Minimum Required Fields |
| :--- | :--- | :--- |
| `Paper` | Person 2 | `paper_id`, `source`, `title`, `authors`, `abstract`, `published_at`, `doi`, `arxiv_id`, `pmid`, `publication_status` |
| `DocumentChunk` | Person 2 | `chunk_id`, `paper_id`, `chunk_index`, `element_type`, `content`, `page_number`, `section`, `figure_table_id` |
| `RetrievedEvidence` | Shared | `chunk_id`, `paper_id`, `title`, `source`, `publication_status`, `content`, `page_number`, `section`, `score`, `doi`, `arxiv_id`, `pmid`, `url` |
| `ResearchState` | Person 1 | `research_id`, `topic`, `paper_ids`, `retrieved_evidence`, `hypothesis`, `experiment_request`, `experiment_result`, `critic_report`, `research_report`, `errors` |
| `Hypothesis` | Person 1 | `hypothesis_id`, `research_question`, `statement`, `rationale`, `supporting_paper_ids`, `baseline`, `metrics` |
| `ExperimentRequest` | Joint | `experiment_id`, `hypothesis_id`, `dataset_ref`, `code_or_template_ref`, `parameters`, `resource_limits` |
| `ExperimentResult` | Person 2 | `experiment_id`, `status`, `metrics`, `logs_ref`, `artifact_refs`, `environment`, `dataset_version` |
| `CriticReport` | Person 1 | `experiment_id`, `verdict`, `checks`, `statistical_summary`, `warnings`, `leakage_flags`, `retry_guidance` |
| `ResearchReport` | Person 1 | `report_id`, `sections`, `citation_map`, `experiment_ids`, `limitations`, `output_path`, `version` |

## 2. Hand-Off Sequence

1. **Person 2 ingestion** (`backend.ingestion.pipeline.ingest_papers`) returns normalized `Paper` objects (with `publication_status`: `"preprint"` for arXiv, `"peer_reviewed"` or `"unknown"` for PubMed), deduplicated by DOI, source ID, and normalized title hash.
2. **Person 2 PDF processor** (`backend.ingestion.pdf_processor.PDFProcessor`) extracts text/table elements with page provenance (`page_number`, `section`, `figure_table_id`) into `DocumentChunk` records.
3. **Person 2 vector store** (`backend.database.vector_store.BaseVectorStore`) exposes:
   - `upsert_papers(papers: list[Paper]) -> int`
   - `upsert_chunks(chunks: list[DocumentChunk]) -> int`
   - `search_chunks(query: str, top_k: int = 5, source: str | None = None) -> list[RetrievedEvidence]`
   - `get_paper(paper_id: str) -> Paper | None`
   - `list_papers(limit: int = 100, source: str | None = None) -> list[Paper]`
   - `save_experiment_result(result: ExperimentResult, hypothesis_id: str | None = None) -> None`
   - `list_experiment_results(limit: int = 50) -> list[ExperimentResult]`
4. **Person 1 Literature Reviewer** consumes `Paper` and `RetrievedEvidence` records and retains `paper_id` + page/section citations.
5. **Person 1 Hypothesis Generator** emits `Hypothesis` and `ExperimentRequest`.
6. **Person 2 Execution Service** (`backend.execution.experiment_runner.ExperimentRunner.run`) validates `ExperimentRequest` with `validator.py`, executes inside the restricted Docker sandbox (`sandbox.py`), logs to MLflow (`tracking.py`), and returns `ExperimentResult`.
7. **Person 1 Critic Agent** consumes `ExperimentResult` and returns `CriticReport` (`verdict`: `"pass" | "warning" | "fail"`).
8. **Person 1 Synthesis Agent** produces `ResearchReport` (Markdown/LaTeX).
9. **Person 2 Dashboard** (`frontend/app.py` and `frontend/pages/*`) renders runs, papers, vector search results, experiment status/metrics/logs/artifacts, and reports.

## 3. Rules

- Never pass unstructured free-form text between modules when a typed schema exists.
- Store large files (PDFs, logs, plots, reports) as artifact paths (`logs_ref`, `artifact_refs`, `output_path`), not inline JSON blobs.
- Always preserve `publication_status` so preprints are never mislabeled as peer-reviewed evidence.
- Note on repository README: The initial `README.md` mentioned Milvus, while the 2-week architecture guide specifies **PostgreSQL + pgvector**. Person 2 implements **PostgreSQL + pgvector** (`backend/database/vector_store.py`) plus an in-memory test double with the same interface so Person 1 can integrate immediately without requiring Docker/Postgres locally.
