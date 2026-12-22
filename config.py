"""Centralized environment-based configuration for Person 2 modules."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://discovery:discovery@localhost:5432/discovery_db",
    )
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "384"))
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "auto")

    arxiv_api_base: str = os.getenv(
        "ARXIV_API_BASE",
        "https://export.arxiv.org/api/query",
    )
    pubmed_api_base: str = os.getenv(
        "PUBMED_API_BASE",
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
    )
    ncbi_api_key: str = os.getenv("NCBI_API_KEY", "")
    ncbi_email: str = os.getenv("NCBI_EMAIL", "researcher@example.com")
    request_timeout_seconds: float = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "20"))

    artifacts_dir: Path = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    pdf_storage_dir: Path = Path(os.getenv("PDF_STORAGE_DIR", "data/pdfs"))

    sandbox_image: str = os.getenv("SANDBOX_IMAGE", "asda-sandbox:latest")
    sandbox_cpu_limit: float = float(os.getenv("SANDBOX_CPU_LIMIT", "1.0"))
    sandbox_memory_limit: str = os.getenv("SANDBOX_MEMORY_LIMIT", "512m")
    sandbox_timeout_seconds: int = int(os.getenv("SANDBOX_TIMEOUT_SECONDS", "60"))
    sandbox_pids_limit: int = int(os.getenv("SANDBOX_PIDS_LIMIT", "64"))
    sandbox_tmpfs_size: str = os.getenv("SANDBOX_TMPFS_SIZE", "64m")

    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow_experiment_name: str = os.getenv(
        "MLFLOW_EXPERIMENT_NAME",
        "autonomous-scientific-discovery",
    )
    mlflow_local_fallback_dir: Path = Path(
        os.getenv("MLFLOW_LOCAL_FALLBACK_DIR", "artifacts/mlflow_local")
    )


settings = Settings()
