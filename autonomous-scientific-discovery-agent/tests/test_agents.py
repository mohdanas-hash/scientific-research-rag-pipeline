import pytest

from backend.agents.state import create_initial_state
from backend.agents.orchestrator import (
    build_research_graph,
    make_retryable_node,
)


def test_research_state_initialization():
    """Verify initial research state."""

    state = create_initial_state(
        "test-001",
        "Does feature selection improve model performance?"
    )

    assert state["research_id"] == "test-001"
    assert state["status"] == "queued"
    assert state["retry_count"] == 0
    assert state["max_retries"] == 2


def test_orchestrator_execution():
    """Verify that the research workflow executes."""

    graph = build_research_graph()

    state = create_initial_state(
        "test-002",
        "Does feature selection improve model performance?"
    )

    result = graph.invoke(
        state,
        config={"configurable": {"thread_id": "test-002"}}
    )

    assert result["status"] == "running"
    assert result["current_step"] == "literature_review"


def test_retry_mechanism():
    """Verify retries after agent failure."""

    calls = {"count": 0}

    def failing_agent(state):
        calls["count"] += 1
        raise ValueError("Temporary failure")

    safe_agent = make_retryable_node(
        failing_agent,
        "test_agent"
    )

    result = safe_agent({
        "max_retries": 2,
        "retry_count": 0,
    })

    assert calls["count"] == 3
    assert result["status"] == "failed"
    assert len(result["errors"]) == 3


def test_successful_agent_execution():
    """Verify that a successful agent does not retry."""

    calls = {"count": 0}

    def successful_agent(state):
        calls["count"] += 1
        return {
            "status": "running",
            "current_step": "completed_test",
        }

    safe_agent = make_retryable_node(
        successful_agent,
        "test_agent"
    )

    result = safe_agent({
        "max_retries": 2,
        "retry_count": 0,
    })

    assert calls["count"] == 1
    assert result["current_step"] == "completed_test"
    assert result["errors"] == []


def test_checkpoint_retrieval():
    """Verify checkpoint saving and retrieval."""

    graph = build_research_graph()

    config = {
        "configurable": {
            "thread_id": "checkpoint-test-001"
        }
    }

    state = create_initial_state(
        "checkpoint-test-001",
        "Test checkpoint functionality"
    )

    graph.invoke(state, config=config)

    saved = graph.get_state(config)

    assert saved.values["research_id"] == "checkpoint-test-001"
    assert saved.values["current_step"] == "literature_review"
