"""Shared typed integration contracts for Person 1 and Person 2.

These dataclasses match docs/api_contracts.md and expose both
to_dict()/from_dict() and Pydantic-compatible model_dump()/model_validate().
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, TypeVar

PublicationStatus = Literal["preprint", "peer_reviewed", "unknown"]
PaperSource = Literal["arxiv", "pubmed", "manual"]
ElementType = Literal["text", "table", "figure", "abstract"]
ExperimentStatus = Literal["succeeded", "failed", "timeout", "rejected"]
CriticVerdict = Literal["pass", "warning", "fail"]

T = TypeVar("T", bound="_BaseContract")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _BaseContract:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    def model_dump(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        return cls(**data)

    @classmethod
    def model_validate(cls: type[T], data: dict[str, Any]) -> T:
        return cls.from_dict(data)


@dataclass
class Paper(_BaseContract):
    """Normalized scientific paper record (Owner: Person 2)."""

    paper_id: str
    source: PaperSource
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    published_at: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    publication_status: PublicationStatus = "unknown"
    pdf_url: str | None = None
    url: str | None = None
    categories: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.paper_id.strip():
            raise ValueError("Paper.paper_id must be non-empty")
        if not self.title.strip():
            raise ValueError("Paper.title must be non-empty")
        if self.source not in ("arxiv", "pubmed", "manual"):
            raise ValueError(f"Unsupported Paper.source: {self.source}")
        if self.publication_status not in ("preprint", "peer_reviewed", "unknown"):
            raise ValueError(f"Unsupported publication_status: {self.publication_status}")


@dataclass
class DocumentChunk(_BaseContract):
    """Extracted document element or text chunk with provenance (Owner: Person 2)."""

    chunk_id: str
    paper_id: str
    chunk_index: int
    element_type: ElementType
    content: str
    page_number: int | None = None
    section: str | None = None
    figure_table_id: str | None = None
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("DocumentChunk.chunk_id must be non-empty")
        if not self.paper_id.strip():
            raise ValueError("DocumentChunk.paper_id must be non-empty")
        if self.chunk_index < 0:
            raise ValueError("DocumentChunk.chunk_index must be >= 0")
        if self.element_type not in ("text", "table", "figure", "abstract"):
            raise ValueError(f"Unsupported element_type: {self.element_type}")


@dataclass
class RetrievedEvidence(_BaseContract):
    """Vector-search result with citation and page provenance (Shared)."""

    chunk_id: str
    paper_id: str
    title: str
    source: PaperSource
    publication_status: PublicationStatus
    content: str
    score: float
    page_number: int | None = None
    section: str | None = None
    figure_table_id: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    url: str | None = None


@dataclass
class Hypothesis(_BaseContract):
    """Testable research hypothesis (Owner: Person 1)."""

    hypothesis_id: str
    research_question: str
    statement: str
    rationale: str
    supporting_paper_ids: list[str] = field(default_factory=list)
    baseline: str = ""
    metrics: list[str] = field(default_factory=list)
    methodology: str = ""


@dataclass
class ResourceLimits(_BaseContract):
    """Execution limits for the isolated Docker sandbox."""

    cpus: float = 1.0
    memory: str = "512m"
    timeout_seconds: int = 60
    pids_limit: int = 64
    network_disabled: bool = True

    def __post_init__(self) -> None:
        if self.cpus <= 0:
            raise ValueError("ResourceLimits.cpus must be > 0")
        if self.timeout_seconds <= 0:
            raise ValueError("ResourceLimits.timeout_seconds must be > 0")
        if self.pids_limit <= 0:
            raise ValueError("ResourceLimits.pids_limit must be > 0")


@dataclass
class ExperimentRequest(_BaseContract):
    """Structured experiment execution request (Owner: Joint)."""

    experiment_id: str
    hypothesis_id: str
    dataset_ref: str
    code_or_template_ref: str
    parameters: dict[str, Any] = field(default_factory=dict)
    resource_limits: dict[str, Any] = field(
        default_factory=lambda: ResourceLimits().to_dict()
    )

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError("ExperimentRequest.experiment_id must be non-empty")
        if not self.hypothesis_id.strip():
            raise ValueError("ExperimentRequest.hypothesis_id must be non-empty")
        if not self.code_or_template_ref.strip():
            raise ValueError("ExperimentRequest.code_or_template_ref must be non-empty")


@dataclass
class ExperimentResult(_BaseContract):
    """Structured experiment execution result (Owner: Person 2)."""

    experiment_id: str
    status: ExperimentStatus
    metrics: dict[str, Any] = field(default_factory=dict)
    logs_ref: str | None = None
    artifact_refs: list[str] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=dict)
    dataset_version: str = "unspecified"
    stdout: str = ""
    stderr: str = ""
    error_message: str | None = None
    duration_seconds: float = 0.0
    mlflow_run_id: str | None = None
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if self.status not in ("succeeded", "failed", "timeout", "rejected"):
            raise ValueError(f"Unsupported ExperimentResult.status: {self.status}")


@dataclass
class CriticReport(_BaseContract):
    """Statistical & scientific critique output (Owner: Person 1)."""

    experiment_id: str
    verdict: CriticVerdict
    checks: list[dict[str, Any]] = field(default_factory=list)
    statistical_summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    leakage_flags: list[str] = field(default_factory=list)
    retry_guidance: str = ""


@dataclass
class ResearchReport(_BaseContract):
    """Final cited research draft metadata (Owner: Person 1)."""

    report_id: str
    sections: dict[str, str] = field(default_factory=dict)
    citation_map: dict[str, str] = field(default_factory=dict)
    experiment_ids: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    output_path: str | None = None
    version: str = "1.0"


@dataclass
class ResearchState(_BaseContract):
    """Shared LangGraph workflow state schema (Owner: Person 1)."""

    research_id: str
    topic: str
    paper_ids: list[str] = field(default_factory=list)
    retrieved_evidence: list[dict[str, Any]] = field(default_factory=list)
    hypothesis: dict[str, Any] | None = None
    experiment_request: dict[str, Any] | None = None
    experiment_result: dict[str, Any] | None = None
    critic_report: dict[str, Any] | None = None
    research_report: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    status: str = "initialized"
    retry_count: int = 0
