"""Experiment runner orchestrating validation, Docker sandbox, MLflow tracking, and persistence."""

from __future__ import annotations

import json
import platform
import shutil
from pathlib import Path
from typing import Any

from backend.database.vector_store import BaseVectorStore
from backend.execution.sandbox import DockerSandbox
from backend.execution.validator import validate_code, validate_experiment_request
from backend.schemas import ExperimentRequest, ExperimentResult
from backend.tracking import ExperimentTracker
from config import settings


class ExperimentRunner:
    """Consumes ExperimentRequest and returns a structured, traceable ExperimentResult."""

    def __init__(
        self,
        sandbox: DockerSandbox | None = None,
        tracker: ExperimentTracker | None = None,
        vector_store: BaseVectorStore | None = None,
        artifacts_dir: Path | None = None,
    ) -> None:
        self.sandbox = sandbox or DockerSandbox()
        self.tracker = tracker or ExperimentTracker()
        self.vector_store = vector_store
        self.artifacts_dir = Path(artifacts_dir or settings.artifacts_dir)

    def _environment_metadata(self) -> dict[str, Any]:
        return {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "sandbox_image": self.sandbox.image,
            "network_disabled": True,
            "non_root_user": self.sandbox.non_root_user,
        }

    def run(
        self,
        request: ExperimentRequest,
        inline_code: str | None = None,
        dataset_version: str = "unspecified",
    ) -> ExperimentResult:
        """Validate, execute, track, and persist a single ExperimentRequest."""
        run_dir = self.artifacts_dir / "experiments" / request.experiment_id
        run_dir.mkdir(parents=True, exist_ok=True)
        env = self._environment_metadata()

        req_validation = validate_experiment_request(request)
        if not req_validation.ok:
            result = ExperimentResult(
                experiment_id=request.experiment_id,
                status="rejected",
                environment=env,
                dataset_version=dataset_version,
                error_message="; ".join(req_validation.errors),
            )
            result.mlflow_run_id = self.tracker.log_experiment(request, result)
            if self.vector_store:
                self.vector_store.save_experiment_result(result, hypothesis_id=request.hypothesis_id)
            return result

        script_path = run_dir / "experiment.py"
        if inline_code is not None:
            code_validation = validate_code(inline_code)
            if not code_validation.ok:
                result = ExperimentResult(
                    experiment_id=request.experiment_id,
                    status="rejected",
                    environment=env,
                    dataset_version=dataset_version,
                    error_message="; ".join(code_validation.errors),
                )
                result.mlflow_run_id = self.tracker.log_experiment(request, result)
                if self.vector_store:
                    self.vector_store.save_experiment_result(result, hypothesis_id=request.hypothesis_id)
                return result
            script_path.write_text(inline_code, encoding="utf-8")
        else:
            source_path = Path(request.code_or_template_ref)
            if not source_path.exists():
                result = ExperimentResult(
                    experiment_id=request.experiment_id,
                    status="failed",
                    environment=env,
                    dataset_version=dataset_version,
                    error_message=f"Code or template not found: {source_path}",
                )
                result.mlflow_run_id = self.tracker.log_experiment(request, result)
                if self.vector_store:
                    self.vector_store.save_experiment_result(result, hypothesis_id=request.hypothesis_id)
                return result
            shutil.copy2(source_path, script_path)

        (run_dir / "params.json").write_text(
            json.dumps(request.parameters, indent=2, default=str),
            encoding="utf-8",
        )

        limits = request.resource_limits or {}
        execution = self.sandbox.run_script(
            run_dir=run_dir,
            script_name="experiment.py",
            cpus=float(limits.get("cpus", settings.sandbox_cpu_limit)),
            memory=str(limits.get("memory", settings.sandbox_memory_limit)),
            timeout_seconds=int(limits.get("timeout_seconds", settings.sandbox_timeout_seconds)),
            pids_limit=int(limits.get("pids_limit", settings.sandbox_pids_limit)),
            network_disabled=bool(limits.get("network_disabled", True)),
        )

        result = ExperimentResult(
            experiment_id=request.experiment_id,
            status=execution.status,  # type: ignore[arg-type]
            metrics=execution.metrics,
            logs_ref=execution.logs_ref,
            artifact_refs=execution.artifact_refs,
            environment=env,
            dataset_version=dataset_version,
            stdout=execution.stdout,
            stderr=execution.stderr,
            error_message=execution.error_message,
            duration_seconds=execution.duration_seconds,
        )
        result.mlflow_run_id = self.tracker.log_experiment(request, result)
        if self.vector_store:
            self.vector_store.save_experiment_result(result, hypothesis_id=request.hypothesis_id)
        return result
