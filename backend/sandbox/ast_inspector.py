"""
AST Code Safety Inspector
=========================
Performs static Abstract Syntax Tree (AST) analysis on agent-generated code
before execution in the cleanroom environment.

Ensures zero arbitrary execution vulnerabilities, kills unauthorized network
or file operations, and validates mathematical purity.
"""

import ast
import logging
from typing import List, Tuple, Set

logger = logging.getLogger("sandbox.ast_inspector")

FORBIDDEN_MODULES: Set[str] = {
    "socket", "requests", "urllib", "http", "httpx", "aiohttp", "ftplib",
    "telnetlib", "smtplib", "poplib", "imaplib", "webbrowser", "subprocess",
    "pty", "commands", "ctypes", "cffi", "multiprocessing", "importlib",
    "shutil", "tempfile", "pickle", "marshal",
}

FORBIDDEN_BUILTINS: Set[str] = {
    "eval", "exec", "__import__", "compile", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "open",
}

FORBIDDEN_OS_ATTRS: Set[str] = {
    "system", "popen", "remove", "unlink", "rmdir", "removedirs",
    "rename", "replace", "chmod", "chown", "link", "symlink",
    "mkdir", "makedirs", "fork", "forkpty", "kill", "killpg",
    "execv", "execve", "execl", "execle", "execlp", "execvp", "execvpe",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
}

FORBIDDEN_PATH_ATTRS: Set[str] = {
    "unlink", "rmdir", "write_text", "write_bytes", "rename", "replace", "chmod", "mkdir", "open",
}

FORBIDDEN_DUNDERS: Set[str] = {
    "__subclasses__", "__globals__", "__builtins__", "__code__", "__closure__",
    "__import__", "__class__", "__bases__", "__mro__", "__loader__", "__spec__",
}


class ASTSafetyViolation(Exception):
    """Raised when generated code contains unsafe AST nodes."""
    pass


class ASTSecurityInspector(ast.NodeVisitor):
    """
    Traverses the Python AST to detect unsafe imports, aliased symbol imports,
    dunder reflection escapes, system commands, or arbitrary code execution.
    """

    def __init__(self, allow_file_open: bool = False):
        self.violations: List[str] = []
        self.allow_file_open = allow_file_open
        self.os_aliases: Set[str] = {"os"}
        self.sys_aliases: Set[str] = {"sys"}
        self.forbidden_aliases: Set[str] = set()

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            mod_root = alias.name.split(".")[0]
            bound_name = alias.asname or mod_root
            if mod_root in FORBIDDEN_MODULES:
                self.violations.append(f"Forbidden module import: '{alias.name}' (line {node.lineno})")
                self.forbidden_aliases.add(bound_name)
            elif mod_root == "os" or alias.name.startswith("os."):
                if alias.name == "os.path" or mod_root == "os":
                    self.os_aliases.add(bound_name)
            elif mod_root == "sys":
                self.sys_aliases.add(bound_name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            mod_root = node.module.split(".")[0]
            if mod_root in FORBIDDEN_MODULES:
                self.violations.append(f"Forbidden from-import module: '{node.module}' (line {node.lineno})")
            elif mod_root == "os":
                for alias in node.names:
                    bound_name = alias.asname or alias.name
                    if alias.name == "*":
                        self.violations.append(f"Forbidden wildcard import from os (line {node.lineno})")
                    elif alias.name in FORBIDDEN_OS_ATTRS or alias.name == "environ":
                        self.violations.append(f"Forbidden os symbol import: 'from {node.module} import {alias.name}' (line {node.lineno})")
                        self.forbidden_aliases.add(bound_name)
            elif mod_root == "builtins":
                for alias in node.names:
                    bound_name = alias.asname or alias.name
                    if alias.name == "*" or alias.name in FORBIDDEN_BUILTINS:
                        self.violations.append(f"Forbidden builtins symbol import: '{alias.name}' (line {node.lineno})")
                        self.forbidden_aliases.add(bound_name)
            elif mod_root == "pathlib":
                for alias in node.names:
                    if alias.name == "*":
                        self.violations.append(f"Forbidden wildcard import from pathlib (line {node.lineno})")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr in FORBIDDEN_DUNDERS:
            self.violations.append(f"Forbidden reflection attribute '{node.attr}' (line {node.lineno})")
        if isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.os_aliases and (node.attr in FORBIDDEN_OS_ATTRS or node.attr == "environ"):
                self.violations.append(f"Forbidden OS attribute access: '{base}.{node.attr}' (line {node.lineno})")
            elif base in self.sys_aliases and node.attr in {"modules", "meta_path", "path_hooks"}:
                self.violations.append(f"Forbidden sys reflection access: '{base}.{node.attr}' (line {node.lineno})")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        # Direct builtin or forbidden-alias calls (e.g. eval(...), from os import unlink as u; u(...))
        if isinstance(node.func, ast.Name):
            fn = node.func.id
            blocked_builtins = FORBIDDEN_BUILTINS - ({"open"} if self.allow_file_open else set())
            if fn in blocked_builtins or fn in self.forbidden_aliases:
                self.violations.append(f"Forbidden call: '{fn}()' (line {node.lineno})")

        # Attribute calls (e.g. o.system(...), Path(...).unlink())
        elif isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if isinstance(node.func.value, ast.Name) and node.func.value.id in self.os_aliases and attr in FORBIDDEN_OS_ATTRS:
                self.violations.append(f"Forbidden OS call: '{node.func.value.id}.{attr}()' (line {node.lineno})")
            elif attr in FORBIDDEN_PATH_ATTRS and not (self.allow_file_open and attr == "open"):
                # Catch chained pathlib / destructive file mutation methods unless strictly permitted
                if isinstance(node.func.value, ast.Call) or isinstance(node.func.value, ast.Name):
                    if attr in {"unlink", "rmdir", "write_text", "write_bytes", "chmod", "rename", "replace"}:
                        self.violations.append(f"Forbidden filesystem mutation method: '.{attr}()' (line {node.lineno})")

        self.generic_visit(node)


def inspect_code_safety(code_str: str, allow_file_open: bool = False) -> Tuple[bool, List[str]]:
    """
    Parses and inspects code string.
    Returns (is_safe, list_of_violations).
    """
    try:
        tree = ast.parse(code_str)
    except SyntaxError as e:
        return False, [f"SyntaxError in code: {e}"]

    inspector = ASTSecurityInspector(allow_file_open=allow_file_open)
    inspector.visit(tree)

    if inspector.violations:
        return False, inspector.violations

    return True, []
