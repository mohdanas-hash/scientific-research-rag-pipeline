
from __future__ import annotations

import operator
from typing import Annotated, Literal
from typing_extensions import NotRequired, TypedDict

# 1. Research paper information
class PaperRecord(TypedDict):
    paper_id: str
    title: str
    source: str
    url: str
    abstract: str
    publication_status: NotRequired[str]


# 2. Evidence extracted from a paper
class EvidencePassage(TypedDict):
    paper_id: str
    passage_id: str
    text: str
    page_number: NotRequired[int]
    section: NotRequired[str]


# 3. Structured literature review
class LiteratureNote(TypedDict):
    paper_id: str
    research_question: str
    methods: str
    dataset: str
    findings: list[str]
    limitations: list[str]
    evidence: list[EvidencePassage]


# 4. Research hypothesis
class Hypothesis(TypedDict):
    hypothesis_id: str
    research_question: str
    statement: str
    rationale: str
    independent_variables: list[str]
    dependent_variable: str
    control_variables: list[str]
    methodology: str
    baseline: str
    evaluation_metrics: list[str]
    supporting_paper_ids: list[str]
    evidence: list[EvidencePassage]
    status: Literal["draft", "validated", "rejected"]


# 5. Experiment output
class ExperimentResult(TypedDict):
    experiment_id: str
    hypothesis_id: str
    status: Literal["completed", "failed", "not_run"]
    metrics: dict[str, float]
    confidence_intervals: dict[str, tuple[float, float]]
    p_values: dict[str, float]
    effect_sizes: dict[str, float]
    leakage_flags: list[str]
    summary: str


# 6. Statistical critique output
class CriticReport(TypedDict):
    experiment_id: str
    decision: Literal["pass", "warning", "fail"]
    reasons: list[str]
    metric_assessment: str
    statistical_assessment: str
    leakage_assessment: str
    unsupported_claims: list[str]


# 7. Shared LangGraph state
class ResearchState(TypedDict):
    research_id: str
    research_question: str
    status: Literal[
        "queued", "running", "completed", "failed"
    ]
    current_step: str

    # Reducers combine results returned by different agents.
    papers: Annotated[list[PaperRecord], operator.add]
    literature_notes: Annotated[list[LiteratureNote], operator.add]
    hypotheses: Annotated[list[Hypothesis], operator.add]
    experiment_results: Annotated[list[ExperimentResult], operator.add]
    critic_reports: Annotated[list[CriticReport], operator.add]
    errors: Annotated[list[str], operator.add]

    final_report: NotRequired[str]
    retry_count: NotRequired[int]
    max_retries: NotRequired[int]


def create_initial_state(
    research_id: str,
    research_question: str,
    max_retries: int = 2,
) -> ResearchState:
    """Create a clean initial state for a research workflow."""

    return {
        "research_id": research_id,
        "research_question": research_question,
        "status": "queued",
        "current_step": "pending",
        "papers": [],
        "literature_notes": [],
        "hypotheses": [],
        "experiment_results": [],
        "critic_reports": [],
        "errors": [],
        "retry_count": 0,
        "max_retries": max_retries,
    }
