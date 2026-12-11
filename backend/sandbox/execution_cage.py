"""
Execution Cage & Hermetic Subprocess Sandbox
============================================
Provides two-stage isolated Python execution for experiment validation:
1. Static AST Inspection (blocks dangerous imports, aliased escapes, reflection, destructive OS calls).
2. Subprocess isolation in an ephemeral temporary workspace with scrubbed environment variables.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import site
import subprocess
import sys
import tempfile
import time
from typing import Dict, Any, Optional

from backend.sandbox.ast_inspector import inspect_code_safety, ASTSafetyViolation


@dataclass
class SandboxResult:
    """Structured output returned by HermeticSandbox."""
    success: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    elapsed_seconds: float = 0.0
    session_id: str = "default_session"
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class HermeticSandbox:
    """
    Hermetic subprocess sandbox with scrubbed environment (no host API keys leaked)
    and isolated temporary working directory per execution.
    """

    def __init__(self, timeout_seconds: int = 15, data_dir: Optional[str] = None):
        self.timeout = max(1, int(timeout_seconds))
        self.data_dir = str(Path(data_dir).resolve()) if data_dir and Path(data_dir).is_dir() else None

    def run(self, code_str: str, session_id: str = "default_session") -> SandboxResult:
        is_safe, violations = inspect_code_safety(code_str)
        if not is_safe:
            return SandboxResult(
                success=False,
                returncode=-1,
                session_id=session_id,
                error=f"AST Safety Cage blocked execution: {'; '.join(violations)}",
            )

        t0 = time.perf_counter()
        # OWASP: Strip parent environment secrets while preserving Python stdlib-first module order
        cwd_resolved = str(Path.cwd().resolve())
        ordered_sys_paths = [
            p for p in sys.path
            if p and os.path.isdir(p) and str(Path(p).resolve()) != cwd_resolved
        ]
        user_site = site.getusersitepackages()
        if user_site and os.path.isdir(user_site) and user_site not in ordered_sys_paths:
            ordered_sys_paths.append(user_site)

        with tempfile.TemporaryDirectory(prefix="svel_sandbox_") as tmpdir:
            if self.data_dir:
                data_link = Path(tmpdir) / "data"
                if not data_link.exists():
                    try:
                        os.symlink(self.data_dir, data_link)
                    except OSError:
                        pass
            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            if ordered_sys_paths:
                clean_env["PYTHONPATH"] = os.pathsep.join(ordered_sys_paths)
            script_path = Path(tmpdir) / "experiment.py"
            script_path.write_text(code_str, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    cwd=tmpdir,
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
                elapsed = time.perf_counter() - t0
                return SandboxResult(
                    success=(proc.returncode == 0),
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    returncode=proc.returncode,
                    elapsed_seconds=elapsed,
                    session_id=session_id,
                    error=None if proc.returncode == 0 else proc.stderr.strip() or f"Exited {proc.returncode}",
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = time.perf_counter() - t0
                return SandboxResult(
                    success=False,
                    stdout=exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                    stderr=exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                    returncode=-1,
                    elapsed_seconds=elapsed,
                    session_id=session_id,
                    error=f"Sandbox timeout after {self.timeout}s",
                )

    def execute(self, code_str: str, session_id: str = "default_session") -> SandboxResult:
        """Compatibility alias for callers invoking .execute()."""
        return self.run(code_str, session_id=session_id)


GodModeSandbox = HermeticSandbox


class CleanroomExecutionCage:
    """
    Two-stage deterministic verification cage for generated experiment scripts:
    1. Static AST Inspection (pre-run, raises ASTSafetyViolation on violation)
    2. Hermetic subprocess execution in HermeticSandbox
    """

    def __init__(self, timeout_seconds: int = 15, data_dir: Optional[str] = None):
        self.timeout = timeout_seconds
        self.sandbox = HermeticSandbox(timeout_seconds=timeout_seconds, data_dir=data_dir)

    def execute_experiment(self, code_str: str, session_id: str = "default_session") -> SandboxResult:
        is_safe, violations = inspect_code_safety(code_str)
        if not is_safe:
            raise ASTSafetyViolation(f"AST Safety Cage blocked execution: {'; '.join(violations)}")
        return self.sandbox.run(code_str, session_id=session_id)


__all__ = [
    "CleanroomExecutionCage",
    "HermeticSandbox",
    "GodModeSandbox",
    "SandboxResult",
    "inspect_code_safety",
]
