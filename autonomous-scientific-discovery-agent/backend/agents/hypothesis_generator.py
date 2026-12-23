
"""
Hypothesis Generator Agent.

Generates structured, testable research hypotheses
from evidence-grounded literature notes.
"""
import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.agents.state import (
    EvidencePassage,
    Hypothesis,
    LiteratureNote,
)

class HypothesisOutput(BaseModel):
    """Validated research hypothesis output."""

    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str = Field(min_length=1)
    research_question: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    independent_variables: list[str] = Field(min_length=1)
    dependent_variable: str = Field(min_length=1)
    control_variables: list[str] = Field(default_factory=list)

    methodology: str = Field(min_length=1)
    baseline: str = Field(min_length=1)
    evaluation_metrics: list[str] = Field(min_length=1)

    supporting_paper_ids: list[str] = Field(min_length=1)
    evidence: list[EvidencePassage] = Field(min_length=1)

    status: Literal["draft", "validated", "rejected"] = "draft"

    @field_validator(
        "independent_variables",
        "control_variables",
        "evaluation_metrics",
        "supporting_paper_ids",
    )
    @classmethod
    def validate_text_lists(cls, values: list[str]) -> list[str]:
        """Reject empty values in list fields."""

        cleaned = [value.strip() for value in values]

        if any(not value for value in cleaned):
            raise ValueError("List items cannot be empty.")

        return cleaned

    @field_validator(
        "hypothesis_id",
        "research_question",
        "statement",
        "rationale",
        "dependent_variable",
        "methodology",
        "baseline",
    )
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Reject blank strings."""

        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

        return value

    def to_hypothesis(self) -> Hypothesis:
        """Convert validated output into shared state format."""

        return self.model_dump()



def validate_hypothesis_against_literature(
    hypothesis: HypothesisOutput,
    literature_notes: list[LiteratureNote],
) -> Hypothesis:
    """
    Validate supporting paper IDs and exact evidence provenance.
    """


    notes_by_id = {
        note["paper_id"]: note
        for note in literature_notes
    }

    available_evidence = {}

    # Validate supporting papers and collect their evidence.
    for paper_id in hypothesis.supporting_paper_ids:
        if paper_id not in notes_by_id:
            raise ValueError(
                f"Supporting paper {paper_id} was not found "
                "in the literature notes."
            )

        note = notes_by_id[paper_id]

        if not note.get("evidence"):
            raise ValueError(
                f"Supporting paper {paper_id} has no evidence passages."
            )

        for passage in note["evidence"]:
            if passage["paper_id"] != paper_id:
                raise ValueError(
                    f"Evidence paper ID mismatch for {paper_id}."
                )

            key = (paper_id, passage["passage_id"])
            if key in available_evidence:
                raise ValueError(
                    f"Duplicate evidence passage ID: {passage['passage_id']}."
                )
            available_evidence[key] = re.sub(
                r"\s+", " ", passage["text"]
            ).strip()

    # Verify every hypothesis evidence passage.
    for passage in hypothesis.evidence:
        paper_id = passage["paper_id"]
        key = (paper_id, passage["passage_id"])

        if paper_id not in hypothesis.supporting_paper_ids:
            raise ValueError(
                f"Evidence paper {paper_id} is not listed "
                "as a supporting paper."
            )

        if key not in available_evidence:
            raise ValueError(
                f"Evidence passage {passage['passage_id']} "
                "was not found in the source literature."
            )

        source_text = available_evidence[key]
        hypothesis_text = re.sub(
            r"\s+", " ", passage["text"]
        ).strip()

        if hypothesis_text != source_text:
            raise ValueError(
                f"Evidence text mismatch for passage "
                f"{passage['passage_id']}."
            )

    return hypothesis.to_hypothesis()


def generate_hypothesis(
    literature_notes: list[LiteratureNote],
    extract_hypothesis: Callable[[list[LiteratureNote]], dict],
) -> Hypothesis:
    """
    Generate and validate a hypothesis using a pluggable extractor.
    """

    if not literature_notes:
        raise ValueError("Literature notes cannot be empty.")

    extracted_data = extract_hypothesis(literature_notes)

    hypothesis_output = HypothesisOutput.model_validate(
        extracted_data
    )

    validated_hypothesis = validate_hypothesis_against_literature(
        hypothesis_output,
        literature_notes,
    )

    return validated_hypothesis