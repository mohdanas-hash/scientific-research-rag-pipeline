
"""
Evidence retrieval and context assembly for the RAG pipeline.

The vector-store search function is injected as a dependency.
This keeps the retriever independent of Person 2's database implementation.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypedDict


class RetrievedPassage(TypedDict):
    paper_id: str
    passage_id: str
    text: str
    score: float | None


SearchFunction = Callable[
    [str, int, list[str] | None],
    Sequence[Mapping[str, Any]],
]


def normalize_query(query: str) -> str:
    """Normalize whitespace and validate a research query."""

    if not isinstance(query, str):
        raise TypeError("Research query must be a string.")

    cleaned_query = re.sub(r"\s+", " ", query).strip()

    if not cleaned_query:
        raise ValueError("Research query cannot be empty.")

    return cleaned_query


def build_retrieval_queries(
    research_question: str,
    additional_queries: list[str] | None = None,
) -> list[str]:
    """
    Prepare unique retrieval queries for a research question.

    Additional queries can be supplied for different research angles.
    """

    queries = [research_question]

    if additional_queries:
        queries.extend(additional_queries)

    unique_queries = []
    seen = set()

    for query in queries:
        normalized = normalize_query(query)
        key = normalized.casefold()

        if key not in seen:
            unique_queries.append(normalized)
            seen.add(key)

    return unique_queries


def _validate_passage(
    passage: Mapping[str, Any],
) -> RetrievedPassage:
    """Validate and normalize a vector-store search result."""

    required_fields = ("paper_id", "passage_id", "text")

    for field in required_fields:
        value = passage.get(field)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Retrieved passage has an invalid {field}."
            )

    score = passage.get("score")

    if score is not None:
        if isinstance(score, bool) or not isinstance(
            score, (int, float)
        ):
            raise ValueError("Passage score must be numeric or None.")

        score = float(score)

    return {
        "paper_id": passage["paper_id"].strip(),
        "passage_id": passage["passage_id"].strip(),
        "text": passage["text"].strip(),
        "score": score,
    }


def retrieve_evidence(
    query: str,
    search_fn: SearchFunction,
    top_k: int = 5,
    paper_ids: list[str] | None = None,
) -> list[RetrievedPassage]:
    """
    Retrieve relevant evidence from an injected vector-store function.

    SearchFunction contract:
        search_fn(query, top_k, paper_ids) -> list of passage dictionaries

    Each returned passage must contain:
        paper_id, passage_id, text

    Optional:
        score
    """

    normalized_query = normalize_query(query)

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if paper_ids is not None:
        if any(
            not isinstance(paper_id, str) or not paper_id.strip()
            for paper_id in paper_ids
        ):
            raise ValueError("paper_ids must contain non-empty strings.")

        paper_ids = list(dict.fromkeys(
            paper_id.strip() for paper_id in paper_ids
        ))

    raw_results = search_fn(
        normalized_query,
        top_k,
        paper_ids,
    )

    if not isinstance(raw_results, Sequence) or isinstance(
        raw_results, (str, bytes)
    ):
        raise TypeError("Search function must return a sequence.")

    retrieved = []
    seen_passages = set()

    for raw_passage in raw_results:
        if not isinstance(raw_passage, Mapping):
            raise TypeError("Each retrieved passage must be a mapping.")

        passage = _validate_passage(raw_passage)

        if paper_ids is not None and passage["paper_id"] not in paper_ids:
            continue

        identity = (
            passage["paper_id"],
            passage["passage_id"],
        )

        if identity in seen_passages:
            continue

        seen_passages.add(identity)
        retrieved.append(passage)

        if len(retrieved) >= top_k:
            break

    return retrieved


def retrieve_for_research(
    research_question: str,
    search_fn: SearchFunction,
    top_k: int = 5,
    additional_queries: list[str] | None = None,
    paper_ids: list[str] | None = None,
) -> list[RetrievedPassage]:
    """Retrieve and merge evidence from multiple research queries."""

    queries = build_retrieval_queries(
        research_question,
        additional_queries,
    )

    all_passages = []
    seen_passages = set()

    for query in queries:
        passages = retrieve_evidence(
            query=query,
            search_fn=search_fn,
            top_k=top_k,
            paper_ids=paper_ids,
        )

        for passage in passages:
            identity = (
                passage["paper_id"],
                passage["passage_id"],
            )

            if identity not in seen_passages:
                all_passages.append(passage)
                seen_passages.add(identity)

    return all_passages


def assemble_context(
    passages: list[RetrievedPassage],
    max_characters: int = 12000,
) -> str:
    """
    Assemble retrieved passages into a citation-ready context.

    The maximum character limit prevents excessively large prompts.
    """

    if isinstance(max_characters, bool) or not isinstance(
        max_characters, int
    ) or max_characters < 1:
        raise ValueError("max_characters must be a positive integer.")

    context_parts = []
    used_characters = 0
    seen_passages = set()

    for raw_passage in passages:
        passage = _validate_passage(raw_passage)

        identity = (
            passage["paper_id"],
            passage["passage_id"],
        )

        if identity in seen_passages:
            continue

        citation = (
            f"[{passage['paper_id']}:{passage['passage_id']}]"
        )

        block = (
            f"CITATION: {citation}\n"
            f"EVIDENCE: {passage['text']}"
        )

        required_characters = len(block) + 2

        if used_characters + required_characters > max_characters:
            if not context_parts:
                raise ValueError(
                    "The first evidence passage exceeds max_characters."
                )
            break

        context_parts.append(block)
        used_characters += required_characters
        seen_passages.add(identity)

    return "\n\n".join(context_parts)


def evaluate_retrieval(
    retrieved_passages: list[RetrievedPassage],
    relevant_passage_ids: set[tuple[str, str]],
    k: int = 5,
) -> dict[str, float]:
    """
    Evaluate retrieval using Precision@K, Recall@K and MRR.

    Relevant passage IDs must be represented as:
        {("paper-001", "passage-001"), ...}

    Recall is measured against the supplied relevant passage set.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    if not relevant_passage_ids:
        raise ValueError("Relevant passage IDs cannot be empty.")

    retrieved_ids = [
        (passage["paper_id"], passage["passage_id"])
        for passage in retrieved_passages[:k]
    ]

    relevant_retrieved = [
        passage_id
        for passage_id in retrieved_ids
        if passage_id in relevant_passage_ids
    ]

    precision_at_k = len(relevant_retrieved) / k

    recall_at_k = (
        len(set(relevant_retrieved)) / len(relevant_passage_ids)
    )

    reciprocal_rank = 0.0

    for rank, passage_id in enumerate(retrieved_ids, start=1):
        if passage_id in relevant_passage_ids:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "mrr": reciprocal_rank,
    }
