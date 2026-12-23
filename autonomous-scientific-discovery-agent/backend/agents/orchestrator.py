"""
LangGraph orchestrator for the Autonomous Scientific Discovery Agent.

Responsibilities:
- Managing the research workflow
- Routing between research agents
- Tracking execution status
- Handling retries and failures
"""

from collections.abc import Callable
from typing import Literal

from langgraph.graph import StateGraph, START, END

from backend.agents.state import ResearchState

from langgraph.checkpoint.memory import MemorySaver


def initialize_research(state: ResearchState) -> dict:
    """Initialize a new research workflow."""

    return {
        "status": "running",
        "current_step": "literature_review",
    }


def make_retryable_node(
    node_function: Callable[[ResearchState], dict],
    step_name: str,
) -> Callable[[ResearchState], dict]:
    """
    Wrap an agent node with retry and failure handling.

    max_retries=2 means:
    1 initial attempt + 2 retry attempts.
    """

    def retryable_node(state: ResearchState) -> dict:
        max_retries = state.get("max_retries", 2)
        previous_retries = state.get("retry_count", 0)
        collected_errors = []

        for attempt in range(max_retries + 1):
            try:
                result = node_function(state)

                return {
                    **result,
                    "retry_count": previous_retries + attempt,
                    "errors": collected_errors,
                }

            except Exception as error:
                collected_errors.append(
                    f"{step_name}, attempt {attempt + 1}: {error}"
                )

        return {
            "status": "failed",
            "current_step": f"{step_name}_failed",
            "retry_count": previous_retries + max_retries,
            "errors": collected_errors,
        }

    return retryable_node


def mark_workflow_failed(state: ResearchState) -> dict:
    """Mark the workflow as failed after all retries are exhausted."""

    return {
        "status": "failed",
        "current_step": "failed",
    }


def route_after_initialization(
    state: ResearchState,
) -> Literal["continue", "failed"]:
    """Check whether initialization succeeded."""

    if state.get("status") == "failed":
        return "failed"

    return "continue"


def build_research_graph():
    """Build and compile the LangGraph research workflow."""

    workflow = StateGraph(ResearchState)

    # Wrap initialization with retry handling
    safe_initialize = make_retryable_node(
        initialize_research,
        "initialize",
    )

    # Register workflow nodes
    workflow.add_node("initialize", safe_initialize)
    workflow.add_node("mark_failed", mark_workflow_failed)

    # Define workflow edges
    workflow.add_edge(START, "initialize")

    workflow.add_conditional_edges(
        "initialize",
        route_after_initialization,
        {
            "continue": END,
            "failed": "mark_failed",
        },
    )

    workflow.add_edge("mark_failed", END)

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)