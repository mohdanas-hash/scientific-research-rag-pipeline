"""Isolated Docker sandbox runner enforcing non-root, no-network, and resource limits."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import settings


@dataclass
class SandboxExecution:
    status: str  # succeeded | failed | timeout
    exit_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    command: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifact_refs: list[str] = field(default_factory=list)
    logs_ref: str | None = None
    error_message: str | None = None


class DockerSandbox:
    """Runs validated Python experiment scripts inside a restricted Docker container."""

    def __init__(
        self,
        image: str | None = None,
        non_root_user: str = "1000:1000",
        tmpfs_size: str | None = None,
    ) -> None:
        self.image = image or settings.sandbox_image
        self.non_root_user = non_root_user
        self.tmpfs_size = tmpfs_size or settings.sandbox_tmpfs_size

    @staticmethod
    def is_docker_available() -> bool:
        return shutil.which("docker") is not None

    def build_command(
        self,
        run_dir: Path,
        script_name: str = "experiment.py",
        cpus: float = 1.0,
        memory: str = "512m",
        pids_limit: int = 64,
        network_disabled: bool = True,
    ) -> list[str]:
        """Construct a hardened docker run command.

        Guarantees:
        - Runs as non-root user (1000:1000)
        - Disables networking by default (--network=none)
        - Read-only root filesystem with bounded non-executable /tmp tmpfs
        - Drops all Linux capabilities and sets no-new-privileges
        - Enforces CPU, memory, and PID limits
        - Never mounts the host Docker socket
        """
        if not network_disabled:
            raise ValueError("DockerSandbox enforces network_disabled=True by security policy.")

        resolved_dir = str(run_dir.resolve())
        if "docker.sock" in resolved_dir:
            raise ValueError("Refusing to mount Docker socket into sandbox container.")

        return [
            "docker",
            "run",
            "--rm",
            "--network=none",
            f"--user={self.non_root_user}",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            f"--tmpfs=/tmp:rw,noexec,nosuid,size={self.tmpfs_size}",
            f"--cpus={cpus}",
            f"--memory={memory}",
            f"--pids-limit={pids_limit}",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONUNBUFFERED=1",
            "-v",
            f"{resolved_dir}:/workspace:rw",
            "-w",
            "/workspace",
            self.image,
            "python",
            script_name,
        ]

    def run_script(
        self,
        run_dir: Path,
        script_name: str = "experiment.py",
        cpus: float = 1.0,
        memory: str = "512m",
        timeout_seconds: int = 60,
        pids_limit: int = 64,
        network_disabled: bool = True,
    ) -> SandboxExecution:
        """Execute script inside run_dir via Docker and capture logs + artifacts."""
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = self.build_command(
            run_dir=run_dir,
            script_name=script_name,
            cpus=cpus,
            memory=memory,
            pids_limit=pids_limit,
            network_disabled=network_disabled,
        )
        log_path = run_dir / "execution.log"

        if not self.is_docker_available():
            msg = "Docker CLI not found on host. Start Docker Desktop/Engine to run sandboxed experiments."
            log_path.write_text(msg + "\n", encoding="utf-8")
            return SandboxExecution(
                status="failed",
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=0.0,
                command=cmd,
                logs_ref=str(log_path),
                error_message=msg,
            )

        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            duration = round(time.monotonic() - start, 3)
            stdout, stderr = proc.stdout or "", proc.stderr or ""
            status = "succeeded" if proc.returncode == 0 else "failed"
            error_msg = None if proc.returncode == 0 else f"Container exited with code {proc.returncode}"
            exit_code: int | None = proc.returncode
        except subprocess.TimeoutExpired as exc:
            duration = round(time.monotonic() - start, 3)
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            status = "timeout"
            exit_code = None
            error_msg = f"Sandbox execution exceeded timeout of {timeout_seconds}s."

        log_path.write_text(
            f"COMMAND: {' '.join(cmd)}\n\n--- STDOUT ---\n{stdout}\n\n--- STDERR ---\n{stderr}\n",
            encoding="utf-8",
        )

        metrics: dict[str, Any] = {}
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            try:
                loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    metrics = loaded
            except Exception as exc:
                stderr += f"\nFailed to parse metrics.json: {exc}"

        artifact_refs = [
            str(p)
            for p in sorted(run_dir.iterdir())
            if p.is_file() and p.name not in (script_name, "execution.log", "params.json")
        ]

        return SandboxExecution(
            status=status,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            command=cmd,
            metrics=metrics,
            artifact_refs=artifact_refs,
            logs_ref=str(log_path),
            error_message=error_msg,
        )
