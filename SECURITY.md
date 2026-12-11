# Security Policy

## Security Architecture

SVEL is designed around fail-closed isolation and zero-secret defaults:

- **Static AST Security Gate (`backend/sandbox/ast_inspector.py`)**: Blocks forbidden modules (`os`, `subprocess`, `socket`, `ctypes`, etc.), aliased imports, destructive filesystem mutations, forbidden builtins (`eval`, `exec`, `compile`, `__import__`, `open`), and dunder reflection escapes before any code executes.
- **Hermetic Subprocess Cage (`backend/sandbox/execution_cage.py`)**: Executes validated scientific compute scripts inside isolated temporary directories with parent environment secrets stripped.
- **BYOK Credential Hygiene (`svel/onboarding.py`)**: Masks interactive API key input, stores local credentials with `0600` permissions in `~/.svel/.env` (or gitignored `./.env`), and redacts sensitive fields from logs.

## Reporting a Vulnerability

If you discover a sandbox escape, AST inspector bypass, credential exposure, or other security vulnerability, please report it responsibly instead of opening a public issue:

- **Email**: `aimlsamarr@gmail.com`
- **Subject**: `[SVEL Security] <short summary>`

Please include a minimal reproduction snippet and affected module path. We aim to acknowledge reports within 48 hours and issue fixes promptly.
