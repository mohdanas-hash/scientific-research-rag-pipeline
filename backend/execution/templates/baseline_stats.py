"""Harmless sample experiment template for sandbox smoke tests.

Reads params.json from /workspace and writes deterministic summary metrics to metrics.json.
"""

import json
import math
from pathlib import Path


def main() -> None:
    params_path = Path("params.json")
    params = json.loads(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}

    baseline = [float(x) for x in params.get("baseline", [0.71, 0.73, 0.72, 0.74])]
    treatment = [float(x) for x in params.get("treatment", [0.78, 0.80, 0.79, 0.81])]

    n_b, n_t = len(baseline), len(treatment)
    mean_b = sum(baseline) / n_b
    mean_t = sum(treatment) / n_t
    var_b = sum((x - mean_b) ** 2 for x in baseline) / max(n_b - 1, 1)
    var_t = sum((x - mean_t) ** 2 for x in treatment) / max(n_t - 1, 1)
    pooled_sd = math.sqrt(((n_b - 1) * var_b + (n_t - 1) * var_t) / max(n_b + n_t - 2, 1))
    cohens_d = (mean_t - mean_b) / pooled_sd if pooled_sd > 0 else 0.0

    metrics = {
        "baseline_mean": round(mean_b, 4),
        "treatment_mean": round(mean_t, 4),
        "delta_mean": round(mean_t - mean_b, 4),
        "cohens_d": round(cohens_d, 4),
        "n_baseline": n_b,
        "n_treatment": n_t,
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
