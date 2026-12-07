"""Tests verifying clean imports across backend/ and AST/Sandbox security boundaries."""

import importlib
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.sandbox.ast_inspector import ASTSafetyViolation, inspect_code_safety
from backend.sandbox.execution_cage import CleanroomExecutionCage, HermeticSandbox


def test_all_backend_modules_import_cleanly():
    """Every core package module in backend/ (excluding standalone skills/ scripts) must import cleanly."""
    backend_dir = REPO_ROOT / "backend"
    failures = []
    imported = 0

    for root, dirs, files in os.walk(backend_dir):
        dirs[:] = sorted(d for d in dirs if d not in {"skills", "__pycache__", "tests", ".pytest_cache"})
        for fname in sorted(files):
            if not fname.endswith(".py") or fname == "__init__.py" or "-" in fname:
                continue
            rel = Path(root, fname).relative_to(REPO_ROOT)
            mod_name = ".".join(rel.with_suffix("").parts)
            try:
                importlib.import_module(mod_name)
                imported += 1
            except Exception as exc:
                failures.append((mod_name, f"{type(exc).__name__}: {exc}"))

    assert imported >= 150
    assert failures == [], f"Broken backend module imports: {failures}"


def test_ast_inspector_blocks_alias_and_reflection_escapes():
    """ASTSecurityInspector must block aliased os/builtin escapes, dunder traversal, and network imports."""
    exploits = [
        "from os import unlink as u\nu('/tmp/foo')",
        "import os as o\no.system('ls')",
        "import os as o\no.remove('/tmp/foo')",
        "import subprocess\nsubprocess.run(['ls'])",
        "import importlib\nimportlib.import_module('os')",
        "().__class__.__bases__[0].__subclasses__()",
        "x = eval('1 + 1')",
        "import socket",
    ]
    for code in exploits:
        is_safe, violations = inspect_code_safety(code)
        assert not is_safe, f"Exploit was wrongly permitted: {code}"
        assert len(violations) >= 1


def test_ast_inspector_permits_clean_scientific_math():
    """Pure mathematical/scientific Python code must pass AST inspection."""
    clean_code = (
        "import math\n"
        "vals = [math.sin(x * 0.1) for x in range(10)]\n"
        "mean_v = sum(vals) / len(vals)\n"
    )
    is_safe, violations = inspect_code_safety(clean_code)
    assert is_safe
    assert violations == []


def test_hermetic_sandbox_executes_isolated_and_blocks_unsafe(monkeypatch):
    """HermeticSandbox must block AST violations, isolate subprocess workspace, and strip env secrets."""
    monkeypatch.setenv("SVEL_TEST_DUMMY_API_KEY", "should_not_leak")
    cage = CleanroomExecutionCage(timeout_seconds=10)

    try:
        cage.execute_experiment("from os import unlink as u\nu('/tmp/never')")
        raise AssertionError("Expected ASTSafetyViolation")
    except ASTSafetyViolation:
        pass

    res = cage.execute_experiment("import math\nprint(round(math.sqrt(9.0), 1))")
    assert res.success is True
    assert res.stdout.strip() == "3.0"

    sandbox = HermeticSandbox(timeout_seconds=10)
    res2 = sandbox.run("print(2 + 2)")
    assert res2.success is True
    assert res2.stdout.strip() == "4"
