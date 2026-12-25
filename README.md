# Autonomous Scientific Discovery Agent (`scientific-research-rag-pipeline`)

Two-member implementation following the **2-Week Development Plan** (`docs/api_contracts.md`).

- **Person 1 — AI Research Lead** (`feature/ai-agents`, `feature/rag-critic`): Orchestrator, Literature Reviewer, Hypothesis Generator, RAG logic, Critic Agent, Synthesis Agent.
- **Person 2 — Engineering Lead** (`feature/data-pipeline`, `feature/docker-dashboard`): arXiv/PubMed ingestion, deduplication, PyMuPDF PDF extraction, PostgreSQL + `pgvector` store, embeddings + vector search, isolated Docker sandbox, MLflow tracking, Streamlit dashboard, and tests.

## Project Structure (Person 2)

```text
backend/
  schemas.py                        # Shared contracts (Paper, ExperimentRequest/Result, etc.)
  tracking.py                       # MLflow tracking + local JSONL fallback
  ingestion/
    arxiv_client.py                 # arXiv API client (preprint labeling, rate limit, retries)
    pubmed_client.py                # PubMed E-utilities client (peer_reviewed/unknown status)
    deduplicator.py                 # DOI / arXiv ID / PMID / title-hash deduplication
    pdf_processor.py                # PyMuPDF text & table extraction with page provenance
    pipeline.py                     # End-to-end ingest_papers() pipeline
  database/
    models.py                       # PostgreSQL + pgvector DDL schema
    connection.py                   # psycopg v3 connection & schema init helpers
    embeddings.py                   # sentence-transformers default + offline hashing fallback
    vector_store.py                 # PgVectorStore + InMemoryVectorStore (same contract)
  execution/
    validator.py                    # Static AST safety validator + limit enforcement
    sandbox.py                      # Hardened Docker runner (--network=none, non-root, read-only)
    experiment_runner.py            # ExperimentRequest -> ExperimentResult orchestration
    templates/baseline_stats.py     # Harmless sample experiment template
frontend/
  app.py                            # Streamlit overview dashboard
  pages/1_Ingestion.py              # Ingestion + PDF upload
  pages/2_Vector_Search.py          # Semantic search with citations & provenance
  pages/3_Experiments.py            # Sandbox runner, metrics, logs, artifacts
  pages/4_Reports.py                # Reports & MLflow tracking ledger
docker/
  Dockerfile.sandbox                # Unprivileged sandbox image (UID 1000)
  Dockerfile.app                    # Streamlit app container
docs/
  api_contracts.md                  # Stable v1.0 contract reference for Person 1 & Person 2
tests/                              # Unit, contract, and sandbox security tests
```

## Quick Start

### 1. Local Tests (works without Docker or PostgreSQL)
```bash
python -m unittest discover -s tests -v
```

### 2. Full Stack with Docker Compose
```bash
cp .env.example .env
docker compose up --build -d postgres mlflow dashboard
# Build the restricted experiment sandbox image:
docker compose --profile build-sandbox build sandbox-image
```
- Streamlit Dashboard: `http://localhost:8501`
- MLflow UI: `http://localhost:5000`
- PostgreSQL + pgvector: `localhost:5432`

### 3. Local Python Environment (without Docker for the app)
> Python 3.11 or 3.12 is recommended for prebuilt wheels (`pydantic`, `pymupdf`, `psycopg`, `torch`, `sentence-transformers`).
```bash
python -m venv .venv
pip install -r requirements.txt
streamlit run frontend/app.py
```

## Integration Note for Person 1
See [`docs/api_contracts.md`](docs/api_contracts.md). You can import `Paper`, `ExperimentRequest`, `ExperimentResult`, `Hypothesis`, `CriticReport`, `ResearchReport`, and `ResearchState` directly from `backend.schemas`, and call `get_vector_store().search_chunks(query, top_k=5)` without needing Docker/Postgres running locally (`InMemoryVectorStore` activates automatically when Postgres is unavailable).
good to go with the next guy 
