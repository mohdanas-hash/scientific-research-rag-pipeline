
import pytest
from pydantic import ValidationError

from backend.agents.hypothesis_generator import (
    HypothesisOutput,
    validate_hypothesis_against_literature,
    generate_hypothesis,
)


@pytest.fixture
def literature_note():
    return {
        "paper_id": "paper-001",
        "research_question": "Does feature selection improve performance?",
        "methods": "Machine learning comparison",
        "dataset": "Benchmark dataset",
        "findings": [
            "Feature selection improved F1-score."
        ],
        "limitations": [
            "Limited dataset size."
        ],
        "evidence": [
            {
                "paper_id": "paper-001",
                "passage_id": "p-001",
                "text": (
                    "Feature selection improved the F1-score "
                    "on imbalanced datasets."
                ),
            }
        ],
    }


@pytest.fixture
def valid_hypothesis_data():
    return {
        "hypothesis_id": "H-001",
        "research_question": (
            "Does feature selection improve model performance?"
        ),
        "statement": "Feature selection may improve F1-score.",
        "rationale": (
            "Removing irrelevant features may improve "
            "predictive performance."
        ),
        "independent_variables": [
            "Feature selection method"
        ],
        "dependent_variable": "F1-score",
        "control_variables": ["Dataset"],
        "methodology": (
            "Compare models with and without feature selection."
        ),
        "baseline": "Model without feature selection.",
        "evaluation_metrics": [
            "F1-score",
            "Precision",
            "Recall",
        ],
        "supporting_paper_ids": ["paper-001"],
        "evidence": [
            {
                "paper_id": "paper-001",
                "passage_id": "p-001",
                "text": (
                    "Feature selection improved the F1-score "
                    "on imbalanced datasets."
                ),
            }
        ],
        "status": "draft",
    }


def test_valid_hypothesis_is_accepted(
    literature_note, valid_hypothesis_data
):
    hypothesis = HypothesisOutput.model_validate(
        valid_hypothesis_data
    )

    result = validate_hypothesis_against_literature(
        hypothesis,
        [literature_note],
    )

    assert result["hypothesis_id"] == "H-001"
    assert result["status"] == "draft"
    assert len(result["evidence"]) == 1


def test_unknown_supporting_paper_is_rejected(
    literature_note, valid_hypothesis_data
):
    valid_hypothesis_data["supporting_paper_ids"] = [
        "paper-999"
    ]

    hypothesis = HypothesisOutput.model_validate(
        valid_hypothesis_data
    )

    with pytest.raises(ValueError, match="not found"):
        validate_hypothesis_against_literature(
            hypothesis,
            [literature_note],
        )


def test_missing_source_evidence_is_rejected(
    literature_note, valid_hypothesis_data
):
    literature_note["evidence"] = []

    hypothesis = HypothesisOutput.model_validate(
        valid_hypothesis_data
    )

    with pytest.raises(
        ValueError,
        match="no evidence passages",
    ):
        validate_hypothesis_against_literature(
            hypothesis,
            [literature_note],
        )


def test_fabricated_evidence_is_rejected(
    literature_note, valid_hypothesis_data
):
    valid_hypothesis_data["evidence"][0]["text"] = (
        "This is fabricated evidence."
    )

    hypothesis = HypothesisOutput.model_validate(
        valid_hypothesis_data
    )

    with pytest.raises(
        ValueError,
        match="Evidence text mismatch",
    ):
        validate_hypothesis_against_literature(
            hypothesis,
            [literature_note],
        )


def test_evidence_from_unsupported_paper_is_rejected(
    literature_note, valid_hypothesis_data
):
    valid_hypothesis_data["evidence"][0]["paper_id"] = (
        "paper-999"
    )

    hypothesis = HypothesisOutput.model_validate(
        valid_hypothesis_data
    )

    with pytest.raises(ValueError, match="not listed"):
        validate_hypothesis_against_literature(
            hypothesis,
            [literature_note],
        )


def test_invalid_status_is_rejected(valid_hypothesis_data):
    valid_hypothesis_data["status"] = "approved"

    with pytest.raises(ValidationError):
        HypothesisOutput.model_validate(
            valid_hypothesis_data
        )


def test_generate_hypothesis_with_mock_extractor(
    literature_note, valid_hypothesis_data
):
    def mock_extractor(notes):
        assert notes[0]["paper_id"] == "paper-001"
        return valid_hypothesis_data

    result = generate_hypothesis(
        [literature_note],
        mock_extractor,
    )

    assert result["hypothesis_id"] == "H-001"
    assert result["status"] == "draft"
    assert len(result["evidence"]) == 1


def test_generate_hypothesis_rejects_empty_literature():
    def mock_extractor(notes):
        return {}

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        generate_hypothesis(
            [],
            mock_extractor,
        )
