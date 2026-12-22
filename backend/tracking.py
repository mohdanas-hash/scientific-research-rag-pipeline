"""Experiment and ingestion tracking via MLflow with local JSON fallback."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.schemas import ExperimentRequest, ExperimentResult
from config import settings

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """Logs pipeline and experiment metadata to MLflow or a local JSONL ledger."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        local_fallback_dir: Path | None = None,
    ) -> None:
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        self.experiment_name = experiment_name or settings.mlflow_experiment_name
        self.local_fallback_dir = Path(local_fallback_dir or settings.mlflow_local_fallback_dir)
        self._mlflow = self._try_init_mlflow()

    def _try_init_mlflow(self) -> Any | None:
        try:
            import mlflow

            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            return mlflow
        except Exception as exc:
            logger.debug("MLflow unavailable (%s); using local JSONL tracker.", exc)
            return None

    def _write_local_record(self, kind: str, payload: dict[str, Any]) -> str:
        self.local_fallback_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"local-{uuid.uuid4().hex[:12]}"
        record = {
            "run_id": run_id,
            "kind": kind,
            "experiment_name": self.experiment_name,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        ledger = self.local_fallback_dir / "runs.jsonl"
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        return run_id

    def log_ingestion_run(self, summary: dict[str, Any]) -> str:
        params = {
            "query": str(summary.get("query", ""))[:250],
            "sources": ",".join(summary.get("sources", [])),
        }
        metrics = {
            "raw_fetched": float(summary.get("raw_fetched", 0)),
            "duplicates_removed": float(summary.get("duplicates_removed", 0)),
            "unique_papers": float(summary.get("unique_papers", 0)),
            "pdfs_processed": float(summary.get("pdfs_processed", 0)),
            "chunks_stored": float(summary.get("chunks_stored", 0)),
            "duration_seconds": float(summary.get("duration_seconds", 0.0)),
        }
        if self._mlflow is not None:
            try:
                with self._mlflow.start_run(run_name="ingestion") as run:
                    self._mlflow.log_params(params)
                    self._mlflow.log_metrics(metrics)
                    return run.info.run_id
            except Exception as exc:
                logger.warning("MLflow ingestion logging failed (%s); falling back locally.", exc)
        return self._write_local_record("ingestion", {"params": params, "metrics": metrics, "summary": summary})

    def log_experiment(self, request: ExperimentRequest, result: ExperimentResult) -> str:
        params = {
            "experiment_id": request.experiment_id,
            "hypothesis_id": request.hypothesis_id,
            "dataset_ref": request.dataset_ref,
            "dataset_version": result.dataset_version,
            "status": result.status,
            **{f"param.{k}": str(v)[:250] for k, v in request.parameters.items()},
        }
        numeric_metrics = {
            k: float(v)
            for k, v in result.metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        numeric_metrics["duration_seconds"] = float(result.duration_seconds)

        if self._mlflow is not None:
            try:
                with self._mlflow.start_run(run_name=f"exp-{request.experiment_id}") as run:
                    self._mlflow.log_params(params)
                    self._mlflow.log_metrics(numeric_metrics)
                    if result.logs_ref and Path(result.logs_ref).exists():
                        self._mlflow.log_artifact(result.logs_ref)
                    for art in result.artifact_refs:
                        if Path(art).exists():
                            self._mlflow.log_artifact(art)
                    return run.info.run_id
            except Exception as exc:
                logger.warning("MLflow experiment logging failed (%s); falling back locally.", exc)
        return self._write_local_record(
            "experiment",
            {
                "params": params,
                "metrics": numeric_metrics,
                "environment": result.environment,
                "logs_ref": result.logs_ref,
                "artifact_refs": result.artifact_refs,
            },
        )

    def read_local_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        ledger = self.local_fallback_dir / "runs.jsonl"
        if not ledger.exists():
            return []
        lines = ledger.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        return list(reversed(records))[:limit]
