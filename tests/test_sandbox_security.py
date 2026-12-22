"""Security and execution tests for DockerSandbox, validator, and ExperimentRunner."""

import tempfile
import unittest
from pathlib import Path

from backend.database.vector_store import InMemoryVectorStore
from backend.execution.experiment_runner import ExperimentRunner
from backend.execution.sandbox import DockerSandbox, SandboxExecution
from backend.execution.validator import validate_code, validate_experiment_request
from backend.schemas import ExperimentRequest
from backend.tracking import ExperimentTracker


class _FakeSandbox(DockerSandbox):
    def run_script(self, run_dir: Path, script_name: str = "experiment.py", **kwargs) -> SandboxExecution:
        log_path = run_dir / "execution.log"
        log_path.write_text("ok\n", encoding="utf-8")
        metrics_path = run_dir / "metrics.json"
        metrics_path.write_text('{"delta_mean": 0.07, "cohens_d": 5.4}', encoding="utf-8")
        return SandboxExecution(
            status="succeeded",
            exit_code=0,
            stdout='{"delta_mean": 0.07}',
            stderr="",
            duration_seconds=0.12,
            metrics={"delta_mean": 0.07, "cohens_d": 5.4},
            artifact_refs=[str(metrics_path)],
            logs_ref=str(log_path),
        )


class TestSandboxSecurity(unittest.TestCase):
    def test_validator_blocks_network_and_subprocess_imports(self) -> None:
        for bad in (
            "import socket\n",
            "import subprocess\n",
            "from urllib import request\n",
            "import os\nos.system('ls')\n",
            "eval('1+1')\n",
            "p = '/var/run/docker.sock'\n",
        ):
            res = validate_code(bad)
            self.assertFalse(res.ok, f"Expected validator to reject:\n{bad}")

    def test_validator_allows_safe_math_code(self) -> None:
        safe = "import json, math\nprint(math.sqrt(9))\n"
        self.assertTrue(validate_code(safe).ok)

    def test_validator_rejects_network_enabled_request(self) -> None:
        req = ExperimentRequest(
            experiment_id="exp-net",
            hypothesis_id="hyp-1",
            dataset_ref="demo",
            code_or_template_ref="backend/execution/templates/baseline_stats.py",
            resource_limits={
                "cpus": 1.0,
                "memory": "256m",
                "timeout_seconds": 30,
                "pids_limit": 32,
                "network_disabled": False,
            },
        )
        res = validate_experiment_request(req)
        self.assertFalse(res.ok)

    def test_docker_command_enforces_hardening_flags(self) -> None:
        sandbox = DockerSandbox(image="asda-sandbox:latest")
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = sandbox.build_command(
                run_dir=Path(tmpdir),
                cpus=1.0,
                memory="512m",
                pids_limit=64,
                network_disabled=True,
            )
            self.assertIn("--network=none", cmd)
            self.assertIn("--user=1000:1000", cmd)
            self.assertIn("--read-only", cmd)
            self.assertIn("--cap-drop=ALL", cmd)
            self.assertIn("--security-opt=no-new-privileges", cmd)
            self.assertIn("--cpus=1.0", cmd)
            self.assertIn("--memory=512m", cmd)
            self.assertIn("--pids-limit=64", cmd)
            self.assertFalse(any("docker.sock" in part for part in cmd))

    def test_experiment_runner_rejects_unsafe_inline_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                sandbox=_FakeSandbox(),
                tracker=ExperimentTracker(local_fallback_dir=Path(tmpdir) / "mlflow"),
                vector_store=InMemoryVectorStore(),
                artifacts_dir=Path(tmpdir) / "artifacts",
            )
            req = ExperimentRequest(
                experiment_id="exp-unsafe",
                hypothesis_id="hyp-1",
                dataset_ref="demo",
                code_or_template_ref="inline",
            )
            result = runner.run(req, inline_code="import requests\nrequests.get('https://example.com')")
            self.assertEqual(result.status, "rejected")
            self.assertIn("requests", result.error_message or "")

    def test_experiment_runner_executes_and_tracks_template(self) -> None:
        store = InMemoryVectorStore()
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = ExperimentTracker(local_fallback_dir=Path(tmpdir) / "mlflow")
            runner = ExperimentRunner(
                sandbox=_FakeSandbox(),
                tracker=tracker,
                vector_store=store,
                artifacts_dir=Path(tmpdir) / "artifacts",
            )
            req = ExperimentRequest(
                experiment_id="exp-safe-001",
                hypothesis_id="hyp-1",
                dataset_ref="synthetic-v1",
                code_or_template_ref="backend/execution/templates/baseline_stats.py",
                parameters={"baseline": [0.7, 0.72], "treatment": [0.8, 0.82]},
            )
            result = runner.run(req, dataset_version="synthetic-v1")
            self.assertEqual(result.status, "succeeded")
            self.assertEqual(result.metrics["delta_mean"], 0.07)
            self.assertIsNotNone(result.mlflow_run_id)
            self.assertEqual(len(store.list_experiment_results()), 1)
            self.assertEqual(len(tracker.read_local_runs()), 1)


if __name__ == "__main__":
    unittest.main()
