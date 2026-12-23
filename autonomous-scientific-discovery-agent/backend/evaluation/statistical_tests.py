"""
Statistical evaluation utilities.

Provides hypothesis tests, confidence intervals, effect sizes,
and multiple-comparison correction.
"""

from collections.abc import Sequence

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def _validate_sample(
    values: Sequence[float],
    name: str,
    minimum_size: int = 2,
) -> np.ndarray:
    """Validate and convert a sample to a finite NumPy array."""

    sample = np.asarray(values, dtype=float)

    if sample.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sample.")

    if len(sample) < minimum_size:
        raise ValueError(
            f"{name} must contain at least {minimum_size} observations."
        )

    if not np.all(np.isfinite(sample)):
        raise ValueError(f"{name} contains non-finite values.")

    return sample


def _mean_confidence_interval(
    values: np.ndarray,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Calculate a t-based confidence interval for the sample mean."""

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    mean = float(np.mean(values))
    standard_error = float(stats.sem(values))

    if standard_error == 0:
        return mean, mean

    interval = stats.t.interval(
        confidence_level,
        df=len(values) - 1,
        loc=mean,
        scale=standard_error,
    )

    return float(interval[0]), float(interval[1])


def cohens_d(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    """Calculate Cohen's d using pooled standard deviation."""

    a = _validate_sample(first, "first")
    b = _validate_sample(second, "second")

    degrees_of_freedom = len(a) + len(b) - 2

    pooled_variance = (
        (len(a) - 1) * np.var(a, ddof=1)
        + (len(b) - 1) * np.var(b, ddof=1)
    ) / degrees_of_freedom

    pooled_std = float(np.sqrt(pooled_variance))

    if pooled_std == 0:
        if np.mean(a) == np.mean(b):
            return 0.0
        raise ValueError(
            "Cohen's d is undefined when pooled standard deviation is zero."
        )

    return float((np.mean(a) - np.mean(b)) / pooled_std)


def paired_t_test(
    before: Sequence[float],
    after: Sequence[float],
    confidence_level: float = 0.95,
) -> dict:
    """Compare two related samples using a paired t-test."""

    first = _validate_sample(before, "before")
    second = _validate_sample(after, "after")

    if len(first) != len(second):
        raise ValueError("Paired samples must have equal lengths.")

    differences = second - first

    if np.all(differences == 0):
        statistic, p_value = 0.0, 1.0
    else:
        test = stats.ttest_rel(second, first)
        statistic = float(test.statistic)
        p_value = float(test.pvalue)

    return {
        "test": "paired_t_test",
        "sample_size": int(len(first)),
        "mean_difference": float(np.mean(differences)),
        "statistic": statistic,
        "p_value": p_value,
        "confidence_interval": _mean_confidence_interval(
            differences, confidence_level
        ),
        "effect_size_cohens_d": (
            float(np.mean(differences) / np.std(differences, ddof=1))
            if np.std(differences, ddof=1) > 0
            else 0.0
        ),
        "confidence_level": confidence_level,
    }


def independent_t_test(
    first: Sequence[float],
    second: Sequence[float],
    equal_variance: bool = False,
) -> dict:
    """Compare two independent samples using Welch's t-test by default."""

    a = _validate_sample(first, "first")
    b = _validate_sample(second, "second")

    test = stats.ttest_ind(
        a,
        b,
        equal_var=equal_variance,
    )

    return {
        "test": "independent_t_test",
        "sample_sizes": [int(len(a)), int(len(b))],
        "mean_difference": float(np.mean(a) - np.mean(b)),
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "effect_size_cohens_d": cohens_d(a, b),
        "equal_variance_assumption": equal_variance,
    }


def mann_whitney_test(
    first: Sequence[float],
    second: Sequence[float],
) -> dict:
    """Non-parametric test for two independent samples."""

    a = _validate_sample(first, "first")
    b = _validate_sample(second, "second")

    test = stats.mannwhitneyu(
        a,
        b,
        alternative="two-sided",
    )

    return {
        "test": "mann_whitney_u",
        "sample_sizes": [int(len(a)), int(len(b))],
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
    }


def wilcoxon_test(
    before: Sequence[float],
    after: Sequence[float],
) -> dict:
    """Non-parametric test for paired observations."""

    first = _validate_sample(before, "before")
    second = _validate_sample(after, "after")

    if len(first) != len(second):
        raise ValueError("Paired samples must have equal lengths.")

    differences = second - first

    if np.all(differences == 0):
        statistic, p_value = 0.0, 1.0
    else:
        test = stats.wilcoxon(first, second)
        statistic = float(test.statistic)
        p_value = float(test.pvalue)

    return {
        "test": "wilcoxon_signed_rank",
        "sample_size": int(len(first)),
        "statistic": statistic,
        "p_value": p_value,
    }


def bootstrap_confidence_interval(
    values: Sequence[float],
    confidence_level: float = 0.95,
    n_resamples: int = 5000,
    random_seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap percentile confidence interval for the sample mean."""

    sample = _validate_sample(values, "values")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100.")

    rng = np.random.default_rng(random_seed)

    indices = rng.integers(
        0,
        len(sample),
        size=(n_resamples, len(sample)),
    )

    bootstrap_means = np.mean(sample[indices], axis=1)

    alpha = 1 - confidence_level

    lower, upper = np.quantile(
        bootstrap_means,
        [alpha / 2, 1 - alpha / 2],
    )

    return float(lower), float(upper)


def correct_multiple_p_values(
    p_values: Sequence[float],
    method: str = "fdr_bh",
    alpha: float = 0.05,
) -> dict:
    """Correct p-values for multiple hypothesis testing."""

    values = np.asarray(p_values, dtype=float)

    if values.ndim != 1 or len(values) == 0:
        raise ValueError("p_values must be a non-empty one-dimensional list.")

    if not np.all(np.isfinite(values)):
        raise ValueError("p_values must be finite.")

    if np.any((values < 0) | (values > 1)):
        raise ValueError("Every p-value must be between 0 and 1.")

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    rejected, adjusted, _, _ = multipletests(
        values,
        alpha=alpha,
        method=method,
    )

    return {
        "method": method,
        "alpha": alpha,
        "original_p_values": values.tolist(),
        "adjusted_p_values": adjusted.tolist(),
        "reject_null": rejected.tolist(),
    }