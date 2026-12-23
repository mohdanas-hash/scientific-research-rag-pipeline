
import pytest

from backend.rag.retriever import (
    normalize_query,
    build_retrieval_queries,
    retrieve_evidence,
    retrieve_for_research,
    assemble_context,
    evaluate_retrieval,
)


@pytest.fixture
def sample_passages():
    return [
        {
            "paper_id": "paper-001",
            "passage_id": "p-001",
            "text": "Feature selection improved F1-score.",
            "score": 0.95,
        },
        {
            "paper_id": "paper-001",
            "passage_id": "p-002",
            "text": "The experiment used an imbalanced dataset.",
            "score": 0.88,
        },
        {
            "paper_id": "paper-002",
            "passage_id": "p-001",
            "text": "Feature selection reduced model complexity.",
            "score": 0.82,
        },
    ]


def mock_search(query, top_k, paper_ids=None):
    results = [
        {
            "paper_id": "paper-001",
            "passage_id": "p-001",
            "text": "Feature selection improved F1-score.",
            "score": 0.95,
        },
        {
            "paper_id": "paper-001",
            "passage_id": "p-002",
            "text": "The experiment used an imbalanced dataset.",
            "score": 0.88,
        },
        {
            "paper_id": "paper-002",
            "passage_id": "p-001",
            "text": "Feature selection reduced model complexity.",
            "score": 0.82,
        },
    ]

    if paper_ids is not None:
        results = [
            item for item in results
            if item["paper_id"] in paper_ids
        ]

    return results[:top_k]


def test_normalize_query():
    result = normalize_query(
        "  Feature   selection   improves F1  "
    )

    assert result == "Feature selection improves F1"


def test_empty_query_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        normalize_query("   ")


def test_non_string_query_is_rejected():
    with pytest.raises(TypeError):
        normalize_query(123)


def test_build_retrieval_queries():
    result = build_retrieval_queries(
        "Feature selection",
        [
            "Feature selection",
            "Model performance",
            "  Model performance  ",
        ],
    )

    assert result == [
        "Feature selection",
        "Model performance",
    ]


def test_retrieve_evidence(sample_passages):
    def search_fn(query, top_k, paper_ids):
        return sample_passages

    result = retrieve_evidence(
        "Feature selection",
        search_fn,
        top_k=2,
    )

    assert len(result) == 2
    assert result[0]["paper_id"] == "paper-001"
    assert result[0]["passage_id"] == "p-001"


def test_duplicate_passages_are_removed():
    duplicate_results = [
        {
            "paper_id": "paper-001",
            "passage_id": "p-001",
            "text": "Evidence passage.",
        },
        {
            "paper_id": "paper-001",
            "passage_id": "p-001",
            "text": "Evidence passage.",
        },
    ]

    result = retrieve_evidence(
        "Research question",
        lambda query, top_k, paper_ids: duplicate_results,
        top_k=5,
    )

    assert len(result) == 1


def test_paper_id_filter():
    result = retrieve_evidence(
        "Feature selection",
        mock_search,
        top_k=5,
        paper_ids=["paper-002"],
    )

    assert len(result) == 1
    assert result[0]["paper_id"] == "paper-002"


def test_invalid_top_k_is_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        retrieve_evidence(
            "Research question",
            mock_search,
            top_k=0,
        )


def test_retrieve_for_research_removes_duplicates():
    result = retrieve_for_research(
        "Feature selection",
        mock_search,
        top_k=3,
        additional_queries=["Model performance"],
    )

    identities = [
        (item["paper_id"], item["passage_id"])
        for item in result
    ]

    assert len(identities) == len(set(identities))
    assert len(result) == 3


def test_assemble_context():
    passages = [
        {
            "paper_id": "paper-001",
            "passage_id": "p-001",
            "text": "Feature selection improved F1-score.",
            "score": 0.95,
        }
    ]

    context = assemble_context(passages)

    assert "[paper-001:p-001]" in context
    assert "Feature selection improved F1-score." in context


def test_assemble_context_respects_character_limit():
    passages = [
        {
            "paper_id": "paper-001",
            "passage_id": "p-001",
            "text": "First evidence passage.",
            "score": 0.95,
        },
        {
            "paper_id": "paper-002",
            "passage_id": "p-002",
            "text": "Second evidence passage.",
            "score": 0.90,
        },
    ]

    context = assemble_context(
        passages,
        max_characters=100,
    )

    assert len(context) <= 100


def test_invalid_context_limit_is_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        assemble_context([], max_characters=0)


def test_evaluate_retrieval():
    retrieved = [
        {
            "paper_id": "paper-001",
            "passage_id": "p-001",
            "text": "Relevant evidence.",
            "score": 0.95,
        },
        {
            "paper_id": "paper-002",
            "passage_id": "p-002",
            "text": "Irrelevant evidence.",
            "score": 0.80,
        },
        {
            "paper_id": "paper-003",
            "passage_id": "p-003",
            "text": "Another relevant passage.",
            "score": 0.75,
        },
    ]

    relevant_ids = {
        ("paper-001", "p-001"),
        ("paper-003", "p-003"),
    }

    metrics = evaluate_retrieval(
        retrieved,
        relevant_ids,
        k=3,
    )

    assert metrics["precision_at_k"] == pytest.approx(2 / 3)
    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(1.0)


def test_evaluate_retrieval_with_no_relevant_result():
    retrieved = [
        {
            "paper_id": "paper-002",
            "passage_id": "p-002",
            "text": "Irrelevant evidence.",
            "score": 0.80,
        }
    ]

    metrics = evaluate_retrieval(
        retrieved,
        {("paper-001", "p-001")},
        k=5,
    )

    assert metrics["precision_at_k"] == 0.0
    assert metrics["recall_at_k"] == 0.0
    assert metrics["mrr"] == 0.0


def test_evaluate_retrieval_rejects_empty_relevant_set():
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_retrieval([], set(), k=5)
