"""Compatibility bridge exposing HermeticSandbox / GodModeSandbox under backend.execution.sandbox."""

from backend.sandbox.execution_cage import (
    CleanroomExecutionCage,
    HermeticSandbox,
    GodModeSandbox,
    SandboxResult,
    inspect_code_safety,
)

__all__ = [
    "CleanroomExecutionCage",
    "HermeticSandbox",
    "GodModeSandbox",
    "SandboxResult",
    "inspect_code_safety",
]
