"""Static safety validator for experiment code and ExperimentRequest limits."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from backend.schemas import ExperimentRequest

BLOCKED_IMPORTS = frozenset(
    {
        "socket",
        "ssl",
        "urllib",
        "urllib3",
        "http",
        "httpx",
        "requests",
        "ftplib",
        "smtplib",
        "subprocess",
        "multiprocessing",
        "ctypes",
        "cffi",
        "pty",
        "shutil",
        "pickle",
        "marshal",
        "webbrowser",
    }
)

BLOCKED_CALLS = frozenset(
    {
        "eval",
        "exec",
        "__import__",
        "compile",
        "input",
        "breakpoint",
    }
)

BLOCKED_ATTR_CALLS = frozenset(
    {
        "os.system",
        "os.popen",
        "os.execv",
        "os.execl",
        "os.spawnl",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.fork",
        "os.kill",
        "pathlib.Path.unlink",
    }
)

_MEMORY_RE = re.compile(r"^\d+[kmgKMG]?$")
_MAX_CPUS = 4.0
_MAX_TIMEOUT_SECONDS = 300
_MAX_PIDS_LIMIT = 256


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_code(code: str) -> ValidationResult:
    """Statically inspect Python experiment code using AST before sandbox execution."""
    errors: list[str] = []
    warnings: list[str] = []

    if not code or not code.strip():
        return ValidationResult(ok=False, errors=["Experiment code is empty."])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(ok=False, errors=[f"SyntaxError in experiment code: {exc}"])

    if "docker.sock" in code:
        errors.append("Forbidden reference to Docker socket detected.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_IMPORTS:
                    errors.append(f"Blocked import '{alias.name}' at line {node.lineno}.")
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            if module in BLOCKED_IMPORTS:
                errors.append(f"Blocked import from '{node.module}' at line {node.lineno}.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                errors.append(f"Blocked builtin call '{node.func.id}()' at line {node.lineno}.")
            elif isinstance(node.func, ast.Attribute):
                dotted = _dotted_name(node.func)
                if dotted in BLOCKED_ATTR_CALLS:
                    errors.append(f"Blocked call '{dotted}()' at line {node.lineno}.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if val.startswith(("/etc/", "/proc/", "/sys/", "/var/run/")):
                errors.append(f"Forbidden host path literal '{val}' at line {node.lineno}.")

    return ValidationResult(ok=not errors, errors=errors, warnings=warnings)


def _dotted_name(node: ast.AST) -> str:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def validate_experiment_request(request: ExperimentRequest) -> ValidationResult:
    """Validate resource limits and referenced code/template safety."""
    errors: list[str] = []
    warnings: list[str] = []

    limits = request.resource_limits or {}
    cpus = float(limits.get("cpus", 1.0))
    memory = str(limits.get("memory", "512m"))
    timeout_seconds = int(limits.get("timeout_seconds", 60))
    pids_limit = int(limits.get("pids_limit", 64))
    network_disabled = bool(limits.get("network_disabled", True))

    if not network_disabled:
        errors.append("Sandbox policy requires network_disabled=True by default.")
    if cpus <= 0 or cpus > _MAX_CPUS:
        errors.append(f"cpus must be in (0, {_MAX_CPUS}], got {cpus}.")
    if not _MEMORY_RE.match(memory):
        errors.append(f"Invalid memory limit format: '{memory}'.")
    if timeout_seconds <= 0 or timeout_seconds > _MAX_TIMEOUT_SECONDS:
        errors.append(f"timeout_seconds must be in [1, {_MAX_TIMEOUT_SECONDS}], got {timeout_seconds}.")
    if pids_limit <= 0 or pids_limit > _MAX_PIDS_LIMIT:
        errors.append(f"pids_limit must be in [1, {_MAX_PIDS_LIMIT}], got {pids_limit}.")

    ref_path = Path(request.code_or_template_ref)
    if ".." in ref_path.parts:
        errors.append("Path traversal ('..') is not allowed in code_or_template_ref.")

    if ref_path.exists() and ref_path.is_file():
        code_result = validate_code(ref_path.read_text(encoding="utf-8", errors="replace"))
        errors.extend(code_result.errors)
        warnings.extend(code_result.warnings)

    return ValidationResult(ok=not errors, errors=errors, warnings=warnings)
