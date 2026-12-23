from backend.agents.literature_reviewer import (
    LiteratureReviewOutput,
    validate_review_against_paper,
    review_paper,
)

import pytest

from backend.agents.literature_reviewer import (
    LiteratureReviewOutput,
    validate_review_against_paper,
)


@pytest.fixture
def sample_paper():
    return {
        "paper_id": "paper-001",
        "title": "Test Research Paper",
        "source": "arXiv",
        "url": "https://example.com",
        "abstract": (
            "We evaluated a machine learning model on Dataset X. "
            "The model achieved 92 percent accuracy."
        ),
    }


@pytest.fixture
def sample_review():
    return LiteratureReviewOutput(
        paper_id="paper-001",
        research_question="How accurate is the model?",
        methods="Machine learning evaluation",
        dataset="Dataset X",
        findings=["The model achieved 92 percent accuracy."],
        limitations=["Not reported in provided abstract."],
        evidence=[
            {
                "paper_id": "paper-001",
                "passage_id": "abstract-001",
                "text": "The model achieved 92 percent accuracy.",
            }
        ],
    )


def test_valid_evidence_is_accepted(sample_paper, sample_review):
    result = validate_review_against_paper(
        sample_paper, sample_review
    )

    assert result["paper_id"] == "paper-001"
    assert len(result["evidence"]) == 1


def test_unsupported_evidence_is_rejected(sample_paper, sample_review):
    sample_review.evidence[0]["text"] = (
        "The model achieved 99 percent accuracy."
    )

    with pytest.raises(ValueError, match="not found"):
        validate_review_against_paper(
            sample_paper, sample_review
        )


def test_wrong_paper_id_is_rejected(sample_paper, sample_review):
    sample_review.paper_id = "paper-999"

    with pytest.raises(ValueError, match="does not match"):
        validate_review_against_paper(
            sample_paper, sample_review
        )


def test_evidence_from_another_paper_is_rejected(
    sample_paper, sample_review
):
    sample_review.evidence[0]["paper_id"] = "paper-999"

    with pytest.raises(ValueError, match="different paper"):
        validate_review_against_paper(
            sample_paper, sample_review
        )

def test_review_paper_integration(sample_paper):
    def mock_extractor(paper):
        return {
            "paper_id": paper["paper_id"],
            "research_question": "How accurate is the model?",
            "methods": "Machine learning evaluation",
            "dataset": "Dataset X",
            "findings": [
                "The model achieved 92 percent accuracy."
            ],
            "limitations": [
                "Not reported in provided abstract."
            ],
            "evidence": [
                {
                    "paper_id": paper["paper_id"],
                    "passage_id": "abstract-001",
                    "text": "The model achieved 92 percent accuracy.",
                }
            ],
        }

    result = review_paper(sample_paper, mock_extractor)

    assert result["paper_id"] == "paper-001"
    assert result["dataset"] == "Dataset X"
    assert len(result["evidence"]) == 1
