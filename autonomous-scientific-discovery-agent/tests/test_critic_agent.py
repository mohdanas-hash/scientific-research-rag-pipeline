
import pytest

from backend.agents.critic_agent import (
    CriticInput,
    evaluate_experiment,
    run_critic_agent,
)


@pytest.fixture
def sample_hypothesis():
    return {
        "hypothesis_id": "hyp-001",
        "research_question": "Does feature selection improve model performance?",
        "statement": "Feature selection improves F1-score.",
        "rationale": "Relevant features may improve generalization.",
        "independent_variables": ["Feature selection method"],
        "dependent_variable": "F1-score",
        "control_variables": ["Dataset", "Model"],
        "methodology": "Compare models with and without feature selection.",
        "baseline": "Model without feature selection.",
        "evaluation_metrics": ["f1_score", "accuracy"],
        "supporting_paper_ids": ["paper-001"],
        "evidence": [
            {
                "paper_id": "paper-001",
                "passage_id": "p-001",
                "text": "Feature selection improved F1-score.",
            }
        ],
        "status": "validated",
    }


@pytest.fixture
def sample_experiment():
    return {
        "experiment_id": "exp-001",
        "hypothesis_id": "hyp-001",
        "status": "completed",
        "metrics": {
            "f1_score": 0.86,
            "accuracy": 0.90,
        },
        "confidence_intervals": {
            "f1_score": (0.82, 0.89),
            "accuracy": (0.87, 0.93),
        },
        "p_values": {
            "f1_score": 0.02,
        },
        "effect_sizes": {
            "f1_score": 0.45,
        },
        "leakage_flags": [],
        "summary": "Feature selection improved model performance.",
    }


def test_critic_returns_pass_for_valid_experiment(
    sample_experiment,
    sample_hypothesis,
):
    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "pass"
    assert report["experiment_id"] == "exp-001"
    assert report["reasons"] == []


def test_critic_returns_warning_for_missing_statistics(
    sample_experiment,
    sample_hypothesis,
):
    sample_experiment["confidence_intervals"] = {}
    sample_experiment["effect_sizes"] = {}

    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "warning"
    assert any(
        "confidence intervals" in reason.lower()
        for reason in report["reasons"]
    )


def test_critic_fails_when_experiment_has_leakage(
    sample_experiment,
    sample_hypothesis,
):
    sample_experiment["leakage_flags"] = [
        "Target information found in a feature."
    ]

    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "fail"
    assert any("leakage" in reason.lower() for reason in report["reasons"])


def test_critic_fails_for_failed_experiment(
    sample_experiment,
    sample_hypothesis,
):
    sample_experiment["status"] = "failed"

    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "fail"


def test_critic_fails_for_experiment_not_run(
    sample_experiment,
    sample_hypothesis,
):
    sample_experiment["status"] = "not_run"

    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "fail"


def test_critic_rejects_mismatched_hypothesis(
    sample_experiment,
    sample_hypothesis,
):
    sample_experiment["hypothesis_id"] = "hyp-999"

    with pytest.raises(ValueError, match="does not match"):
        run_critic_agent(
            sample_experiment,
            sample_hypothesis,
        )


def test_critic_warns_about_unsupported_claims(
    sample_experiment,
    sample_hypothesis,
):
    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
        unsupported_claims=["The model is perfect."],
    )

    assert report["decision"] == "warning"
    assert report["unsupported_claims"] == [
        "The model is perfect."
    ]


def test_critic_fails_for_invalid_p_value(
    sample_experiment,
    sample_hypothesis,
):
    sample_experiment["p_values"] = {
        "f1_score": 1.5
    }

    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "fail"


def test_critic_fails_for_invalid_confidence_interval(
    sample_experiment,
    sample_hypothesis,
):
    sample_experiment["confidence_intervals"] = {
        "f1_score": (0.90, 0.80),
        "accuracy": (0.87, 0.93),
    }

    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "fail"


def test_critic_warns_when_expected_metric_is_missing(
    sample_experiment,
    sample_hypothesis,
):
    del sample_experiment["metrics"]["accuracy"]

    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "warning"
    assert any(
        "missing" in reason.lower()
        for reason in report["reasons"]
    )


def test_critic_fails_when_no_metrics_are_reported(
    sample_experiment,
    sample_hypothesis,
):
    sample_experiment["metrics"] = {}

    report = run_critic_agent(
        sample_experiment,
        sample_hypothesis,
    )

    assert report["decision"] == "fail"


def test_critic_input_rejects_empty_claim():
    with pytest.raises(ValueError):
        CriticInput(
            experiment_result={
                "experiment_id": "exp-001",
                "hypothesis_id": "hyp-001",
                "status": "completed",
                "metrics": {"accuracy": 0.9},
                "confidence_intervals": {},
                "p_values": {},
                "effect_sizes": {},
                "leakage_flags": [],
                "summary": "Completed.",
            },
            hypothesis={
                "hypothesis_id": "hyp-001",
                "research_question": "Question?",
                "statement": "Statement.",
                "rationale": "Rationale.",
                "independent_variables": ["X"],
                "dependent_variable": "Y",
                "control_variables": [],
                "methodology": "Method.",
                "baseline": "Baseline.",
                "evaluation_metrics": ["accuracy"],
                "supporting_paper_ids": ["paper-001"],
                "evidence": [
                    {
                        "paper_id": "paper-001",
                        "passage_id": "p-001",
                        "text": "Evidence.",
                    }
                ],
                "status": "validated",
            },
            unsupported_claims=["  "],
        )


def test_critic_report_contains_all_required_fields(
    sample_experiment,
    sample_hypothesis,
):
    report = evaluate_experiment(
        CriticInput(
            experiment_result=sample_experiment,
            hypothesis=sample_hypothesis,
        )
    )

    expected_fields = {
        "experiment_id",
        "decision",
        "reasons",
        "metric_assessment",
        "statistical_assessment",
        "leakage_assessment",
        "unsupported_claims",
    }

    assert set(report.keys()) == expected_fields
