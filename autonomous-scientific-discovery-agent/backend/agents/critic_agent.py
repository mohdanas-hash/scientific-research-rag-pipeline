
"""
Critic Agent for the Autonomous Scientific Discovery Agent.

Evaluates experiment quality, statistical validity, data leakage,
and whether research conclusions are supported by evidence.
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.agents.state import (
    CriticReport,
    ExperimentResult,
    Hypothesis,
)


class CriticInput(BaseModel):
    """Validated input for the Critic Agent."""

    model_config = ConfigDict(extra="forbid")

    experiment_result: ExperimentResult
    hypothesis: Hypothesis
    unsupported_claims: list[str] = Field(default_factory=list)

    @field_validator("unsupported_claims")
    @classmethod
    def validate_claims(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]

        if any(not value for value in cleaned):
            raise ValueError("Unsupported claims cannot contain empty text.")

        return cleaned


class CriticOutput(BaseModel):
    """Structured scientific quality assessment."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    decision: Literal["pass", "warning", "fail"]
    reasons: list[str] = Field(default_factory=list)
    metric_assessment: str = Field(min_length=1)
    statistical_assessment: str = Field(min_length=1)
    leakage_assessment: str = Field(min_length=1)
    unsupported_claims: list[str] = Field(default_factory=list)

    def to_critic_report(self) -> CriticReport:
        return self.model_dump()


SUPPORTED_METRICS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f1_score",
    "roc_auc",
    "auc",
    "pr_auc",
    "mae",
    "mse",
    "rmse",
    "r2",
    "r_squared",
    "log_loss",
    "brier_score",
    "mape",
    "smape",
    "specificity",
    "balanced_accuracy",
}


def _validate_numeric_results(result: ExperimentResult) -> list[str]:
    """Find invalid metric and statistical values."""

    problems = []

    for metric, value in result["metrics"].items():
        if not isinstance(metric, str) or not metric.strip():
            problems.append("A metric has an invalid name.")
            continue

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"Metric {metric} is not numeric.")
            continue

        if not _is_finite(value):
            problems.append(f"Metric {metric} is not finite.")

    for metric, interval in result["confidence_intervals"].items():
        if metric not in result["metrics"]:
            problems.append(
                f"Confidence interval references unknown metric {metric}."
            )
            continue

        if (
            not isinstance(interval, (tuple, list))
            or len(interval) != 2
        ):
            problems.append(
                f"Confidence interval for {metric} must have two bounds."
            )
            continue

        lower, upper = interval

        if (
            isinstance(lower, bool)
            or isinstance(upper, bool)
            or not isinstance(lower, (int, float))
            or not isinstance(upper, (int, float))
            or not _is_finite(lower)
            or not _is_finite(upper)
            or lower > upper
        ):
            problems.append(
                f"Confidence interval for {metric} is invalid."
            )

    for metric, value in result["p_values"].items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not _is_finite(value)
            or not 0 <= value <= 1
        ):
            problems.append(f"P-value for {metric} must be between 0 and 1.")

    for metric, value in result["effect_sizes"].items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not _is_finite(value)
        ):
            problems.append(f"Effect size for {metric} must be finite.")

    return problems


def _is_finite(value: int | float) -> bool:
    """Check whether a number is finite."""
    import math
    return math.isfinite(value)


def _assess_metrics(
    result: ExperimentResult,
    hypothesis: Hypothesis,
) -> tuple[str, list[str]]:
    """Check whether reported metrics are relevant and interpretable."""

    problems = []
    metrics = result["metrics"]

    if not metrics:
        return "No evaluation metrics were reported.", [
            "Experiment contains no evaluation metrics."
        ]

    metric_names = {name.lower() for name in metrics}

    supported = metric_names.intersection(SUPPORTED_METRICS)

    if not supported:
        problems.append(
            "No recognized standard evaluation metric was reported."
        )

    expected_metrics = {
        name.lower()
        for name in hypothesis["evaluation_metrics"]
    }

    missing = expected_metrics - metric_names

    if missing:
        problems.append(
            "Expected evaluation metrics missing: "
            + ", ".join(sorted(missing))
        )

    assessment = (
        "Reported metrics: " + ", ".join(sorted(metric_names))
        + f". Recognized metrics: {len(supported)}."
    )

    return assessment, problems


def _assess_statistics(
    result: ExperimentResult,
) -> tuple[str, list[str]]:
    """Check statistical reporting and numerical validity."""

    problems = _validate_numeric_results(result)

    if result["status"] == "completed":
        if not result["confidence_intervals"]:
            problems.append(
                "No confidence intervals reported; uncertainty is unclear."
            )

        if not result["effect_sizes"]:
            problems.append(
                "No effect sizes reported; practical significance is unclear."
            )

    if result["p_values"] and not result["effect_sizes"]:
        problems.append(
            "P-values are reported without effect sizes."
        )

    if result["p_values"] and not result["confidence_intervals"]:
        problems.append(
            "P-values are reported without confidence intervals."
        )

    if problems:
        assessment = (
            "Statistical review identified issues: "
            + " ".join(problems)
        )
    else:
        assessment = (
            "Reported statistical values passed basic validity checks. "
            "This does not independently verify the statistical methodology."
        )

    return assessment, problems


def _assess_leakage(
    result: ExperimentResult,
) -> tuple[str, list[str]]:
    """Evaluate recorded data leakage warnings."""

    flags = result["leakage_flags"]

    if flags:
        problems = [
            f"Potential data leakage: {flag}"
            for flag in flags
        ]

        return (
            "Potential leakage was reported by the experiment pipeline.",
            problems,
        )

    return (
        "No leakage flags were reported by the experiment pipeline. "
        "This does not prove that the experiment is leakage-free.",
        [],
    )


def evaluate_experiment(
    critic_input: CriticInput,
) -> CriticReport:
    """
    Evaluate an experiment and produce a structured CriticReport.

    Decision policy:
    - fail: experiment failed/not run, mismatched IDs, invalid numerical data,
      or potential data leakage.
    - warning: missing metrics, missing statistical evidence,
      or unsupported conclusions.
    - pass: no detected issues in the supplied information.
    """

    result = critic_input.experiment_result
    hypothesis = critic_input.hypothesis

    if result["hypothesis_id"] != hypothesis["hypothesis_id"]:
        raise ValueError(
            "Experiment hypothesis_id does not match the supplied hypothesis."
        )

    reasons = []

    if result["status"] != "completed":
        reasons.append(
            f"Experiment status is '{result['status']}', not completed."
        )

    metric_assessment, metric_problems = _assess_metrics(
        result,
        hypothesis,
    )

    statistical_assessment, statistical_problems = _assess_statistics(
        result
    )

    leakage_assessment, leakage_problems = _assess_leakage(result)

    reasons.extend(metric_problems)
    reasons.extend(statistical_problems)
    reasons.extend(leakage_problems)

    if critic_input.unsupported_claims:
        reasons.append(
            "Unsupported research claims were identified."
        )

    invalid_numerical_data = any(
        not problem.startswith(
            "Confidence interval references unknown metric "
    )
    for problem in _validate_numeric_results(result)
   )

    if (
        result["status"] != "completed"
        or not result["metrics"]
        or invalid_numerical_data
        or leakage_problems
    ):
        decision = "fail"

    elif reasons:
        decision = "warning"

    else:
        decision = "pass"

    output = CriticOutput(
        experiment_id=result["experiment_id"],
        decision=decision,
        reasons=reasons,
        metric_assessment=metric_assessment,
        statistical_assessment=statistical_assessment,
        leakage_assessment=leakage_assessment,
        unsupported_claims=critic_input.unsupported_claims,
    )

    return output.to_critic_report()


def run_critic_agent(
    experiment_result: ExperimentResult,
    hypothesis: Hypothesis,
    unsupported_claims: Sequence[str] | None = None,
) -> CriticReport:
    """Public entry point for the Critic Agent."""

    critic_input = CriticInput(
        experiment_result=experiment_result,
        hypothesis=hypothesis,
        unsupported_claims=list(unsupported_claims or []),
    )

    return evaluate_experiment(critic_input)
