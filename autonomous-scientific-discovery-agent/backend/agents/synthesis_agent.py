"""
Synthesis Agent.

Creates a scientific research report from evidence-grounded literature,
validated hypotheses, completed experiments, and critic reports.
"""

from pydantic import BaseModel, ConfigDict, Field

from backend.agents.state import ResearchState


class SynthesisOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    research_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    abstract: str
    introduction: str
    methodology: str
    results: str
    discussion: str
    limitations: str
    references: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        return f"""# {self.title}

## Abstract
{self.abstract}

## 1. Introduction
{self.introduction}

## 2. Methodology
{self.methodology}

## 3. Results
{self.results}

## 4. Discussion
{self.discussion}

## 5. Limitations
{self.limitations}

## References
{chr(10).join(self.references) if self.references else "No references available."}
"""


def _clean(value: str) -> str:
    return value.strip() if isinstance(value, str) else ""


def _get_verified_experiments(state: ResearchState) -> list[dict]:
    """Only completed experiments without a critic fail decision."""
    reports = {
        report["experiment_id"]: report
        for report in state.get("critic_reports", [])
    }

    verified = []

    for experiment in state.get("experiment_results", []):
        if experiment["status"] != "completed":
            continue

        critic = reports.get(experiment["experiment_id"])

        # A critic report is required before treating results as verified.
        if critic is None:
            continue

        if critic["decision"] == "fail":
            continue

        verified.append(experiment)

    return verified


def build_synthesis_output(state: ResearchState) -> SynthesisOutput:
    """Build a deterministic report using only supplied project evidence."""

    question = _clean(state.get("research_question", ""))
    notes = state.get("literature_notes", [])
    hypotheses = [
        item for item in state.get("hypotheses", [])
        if item["status"] == "validated"
    ]
    verified_experiments = _get_verified_experiments(state)

    paper_ids = {paper["paper_id"] for paper in state.get("papers", [])}
    paper_ids.update(note["paper_id"] for note in notes)

    # Introduction
    introduction_parts = [
        f"This research investigates the following question: {question}"
    ]

    for note in notes:
        introduction_parts.append(
            f"Paper {note['paper_id']}: {note['research_question']}"
        )
        if note["findings"]:
            introduction_parts.append(
                "Reported findings: " + "; ".join(note["findings"])
            )
        if note["limitations"]:
            introduction_parts.append(
                "Reported limitations: " + "; ".join(note["limitations"])
            )

    introduction = "\n\n".join(introduction_parts)

    # Methodology
    methodology_parts = []

    for hypothesis in hypotheses:
        methodology_parts.append(
            f"Hypothesis {hypothesis['hypothesis_id']}: "
            f"{hypothesis['statement']}\n"
            f"Method: {hypothesis['methodology']}\n"
            f"Baseline: {hypothesis['baseline']}\n"
            f"Evaluation metrics: "
            f"{', '.join(hypothesis['evaluation_metrics'])}"
        )

    methodology = (
        "\n\n".join(methodology_parts)
        if methodology_parts
        else "No validated hypotheses were available."
    )

    # Results
    results_parts = []

    for experiment in verified_experiments:
        metrics = ", ".join(
            f"{name}={value}"
            for name, value in experiment["metrics"].items()
        )

        results_parts.append(
            f"Experiment {experiment['experiment_id']} "
            f"(hypothesis: {experiment['hypothesis_id']}):\n"
            f"Metrics: {metrics}\n"
            f"Summary: {experiment['summary']}"
        )

    if not results_parts:
        results = (
            "No experiment results were included as verified results. "
            "Experiments without a Critic Report, experiments that were "
            "not completed, and experiments marked fail are not presented "
            "as successful findings."
        )
    else:
        results = "\n\n".join(results_parts)

    # Discussion
    discussion_parts = []

    if verified_experiments:
        discussion_parts.append(
            "The discussion is limited to the completed experiments "
            "that received a critic decision of pass or warning."
        )
    else:
        discussion_parts.append(
            "No verified experiment results are currently available. "
            "Therefore, no experimental conclusion can be established."
        )

    warning_reports = [
        report for report in state.get("critic_reports", [])
        if report["decision"] == "warning"
    ]

    if warning_reports:
        discussion_parts.append(
            "Some experiments received critic warnings. "
            "Their interpretation should account for the following issues: "
            + "; ".join(
                reason
                for report in warning_reports
                for reason in report["reasons"]
            )
        )

    discussion = "\n\n".join(discussion_parts)

    # Limitations
    limitation_parts = []

    for note in notes:
        for limitation in note["limitations"]:
            limitation_parts.append(
                f"Paper {note['paper_id']}: {limitation}"
            )

    failed_or_unrun = [
        experiment for experiment in state.get("experiment_results", [])
        if experiment["status"] != "completed"
    ]

    if failed_or_unrun:
        limitation_parts.append(
            f"{len(failed_or_unrun)} experiment(s) were failed or not run."
        )

    if not verified_experiments:
        limitation_parts.append(
            "No verified experimental results are available."
        )

    if not notes:
        limitation_parts.append(
            "No structured literature review notes are available."
        )

    limitations = (
        "\n".join(f"- {item}" for item in limitation_parts)
        if limitation_parts
        else "No additional limitations were recorded in the supplied state."
    )

    # References are limited to known paper IDs.
    references = [f"Paper ID: {paper_id}" for paper_id in sorted(paper_ids)]

    abstract = (
        f"This report addresses: {question}. "
        f"It includes {len(notes)} literature review(s), "
        f"{len(hypotheses)} validated hypothesis/hypotheses, and "
        f"{len(verified_experiments)} critic-reviewed completed experiment(s). "
        "Conclusions are restricted to the evidence available in the research "
        "state."
    )

    title = (
        f"Scientific Research Report: {question}"
        if question
        else "Scientific Research Report"
    )

    return SynthesisOutput(
        research_id=state["research_id"],
        title=title,
        abstract=abstract,
        introduction=introduction,
        methodology=methodology,
        results=results,
        discussion=discussion,
        limitations=limitations,
        references=references,
    )


def synthesize_research(state: ResearchState) -> dict:
    """LangGraph-compatible synthesis node."""
    output = build_synthesis_output(state)

    return {
        "final_report": output.to_markdown(),
        "current_step": "synthesis_completed",
    }