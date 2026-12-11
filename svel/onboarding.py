"""
Interactive BYOK & Smart Tiered Model Onboarding for SVEL.

Guides first-time users (or `--setup` / `/keys` invocations) through selecting
a single LLM provider, entering one masked API key, optionally customizing
Complex vs Normal/Fast tiered models, and persisting configuration safely to
`~/.svel/.env` (chmod 600), `./.env` (gitignored), or keeping it session-only.
"""

from __future__ import annotations

import getpass
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Prompt
    from rich.table import Table
    from rich import box

    HAS_RICH = True
except ImportError:
    Console = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Prompt = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    box = None  # type: ignore[assignment]
    HAS_RICH = False


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata and default tiered model presets for an LLM provider."""

    index: str
    provider_id: str
    display_name: str
    env_var: str
    alt_env_vars: Tuple[str, ...]
    default_complex_model: str
    default_fast_model: str
    notes: str


PROVIDER_SPECS: Tuple[ProviderSpec, ...] = (
    ProviderSpec(
        index="1",
        provider_id="nvidia",
        display_name="NVIDIA NIM",
        env_var="NVIDIA_API_KEY",
        alt_env_vars=("NVIDIA_NIM_API_KEY",),
        default_complex_model="moonshotai/kimi-k3.1-pro",
        default_fast_model="moonshotai/kimi-k3.1-pro",
        notes="Frontier reasoning (moonshotai/kimi-k3.1-pro, low thinking + SSE streaming)",
    ),
    ProviderSpec(
        index="2",
        provider_id="anthropic",
        display_name="Anthropic",
        env_var="ANTHROPIC_API_KEY",
        alt_env_vars=(),
        default_complex_model="claude-opus-5-5",
        default_fast_model="claude-sonnet-5-5",
        notes="Frontier reasoning (claude-opus-5-5 / claude-fable-5-2) + fast tier (claude-sonnet-5-5)",
    ),
    ProviderSpec(
        index="3",
        provider_id="gemini",
        display_name="Google (Gemini)",
        env_var="GEMINI_API_KEY",
        alt_env_vars=("GOOGLE_API_KEY",),
        default_complex_model="gemini-4-hydrogen",
        default_fast_model="gemini-4-hydrogen",
        notes="Honors GEMINI_API_KEY and GOOGLE_API_KEY (gemini-4-hydrogen)",
    ),
    ProviderSpec(
        index="4",
        provider_id="openai",
        display_name="OpenAI",
        env_var="OPENAI_API_KEY",
        alt_env_vars=(),
        default_complex_model="gpt-6.2-sol",
        default_fast_model="gpt-6.2-sol",
        notes="Frontier reasoning & fast synthesis (gpt-6.2-sol / gpt-6.2-astra)",
    ),
    ProviderSpec(
        index="5",
        provider_id="openrouter",
        display_name="OpenRouter",
        env_var="OPENROUTER_API_KEY",
        alt_env_vars=(),
        default_complex_model="openai/gpt-6.2-sol",
        default_fast_model="google/gemini-4-hydrogen",
        notes="Unified OpenAI-compatible gateway (openrouter.ai/api/v1)",
    ),
)

_PROVIDER_BY_KEY: Dict[str, ProviderSpec] = {}
for _spec in PROVIDER_SPECS:
    _PROVIDER_BY_KEY[_spec.index] = _spec
    _PROVIDER_BY_KEY[_spec.provider_id] = _spec
    _PROVIDER_BY_KEY[_spec.display_name.lower()] = _spec
_PROVIDER_BY_KEY["google"] = _PROVIDER_BY_KEY["gemini"]
_PROVIDER_BY_KEY["nim"] = _PROVIDER_BY_KEY["nvidia"]
_PROVIDER_BY_KEY["nvidia-nim"] = _PROVIDER_BY_KEY["nvidia"]
_PROVIDER_BY_KEY["nvidia_nim"] = _PROVIDER_BY_KEY["nvidia"]

SVEL_HOME_DIR = Path.home() / ".svel"
SVEL_HOME_ENV = SVEL_HOME_DIR / ".env"

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PLACEHOLDER_VALUES = frozenset(
    {
        "disabled",
        "redacted",
        "none",
        "null",
        "dummy",
        "placeholder",
        "example",
        "replace_me",
        "changeme",
        "unset",
        "not_configured",
        "your-api-key",
        "your_api_key",
        "your_api_key_here",
        "sk-...",
    }
)


def _is_usable_key(value: Optional[str]) -> bool:
    """Return True if an env var holds a non-empty, non-placeholder API key."""
    cleaned = (value or "").strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_VALUES or any(
        m in lowered for m in ("your_", "placeholder", "changeme", "replace_me", "replace_")
    ):
        return False
    return True


def get_provider_spec(provider_or_choice: str) -> Optional[ProviderSpec]:
    """Resolve a numeric choice ('1'-'5') or provider alias to a ProviderSpec."""
    normalized = (provider_or_choice or "").strip().lower()
    return _PROVIDER_BY_KEY.get(normalized)


def get_provider_defaults(provider_id: str) -> Tuple[str, str]:
    """
    Return `(complex_model, fast_model)` defaults for a provider.

    Prefers live defaults exported by `backend.llm_manager` when present,
    falling back to `PROVIDER_SPECS`.
    """
    spec = get_provider_spec(provider_id)
    fallback_complex = spec.default_complex_model if spec else "moonshotai/kimi-k3.1-pro"
    fallback_fast = spec.default_fast_model if spec else "moonshotai/kimi-k3.1-pro"
    canon_id = spec.provider_id if spec else provider_id.lower().strip()

    try:
        from backend import llm_manager as lm  # type: ignore

        tiers = getattr(lm, "MODEL_TIERS", None)
        if isinstance(tiers, dict):
            prov_map = tiers.get("providers") if isinstance(tiers.get("providers"), dict) else tiers
            entry = prov_map.get(canon_id) or (prov_map.get("google") if canon_id == "gemini" else None)
            if isinstance(entry, dict):
                c_mod = entry.get("complex") or entry.get("frontier")
                f_mod = entry.get("normal") or entry.get("fast")
                if c_mod and f_mod:
                    return str(c_mod), str(f_mod)
            elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                return str(entry[0]), str(entry[1])

        defaults = getattr(lm, "PROVIDER_DEFAULT_MODELS", None)
        if isinstance(defaults, dict):
            entry = defaults.get(canon_id) or (defaults.get("google") if canon_id == "gemini" else None)
            if isinstance(entry, dict):
                c_mod = entry.get("complex") or entry.get("default")
                f_mod = entry.get("normal") or entry.get("fast") or c_mod
                if c_mod:
                    return str(c_mod), str(f_mod or fallback_fast)
            elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                return str(entry[0]), str(entry[1])
            elif isinstance(entry, str) and entry:
                return entry, entry
    except Exception:
        pass

    return fallback_complex, fallback_fast


def mask_secret(secret: Optional[str]) -> str:
    """Return a non-reversible masked representation of an API key."""
    val = (secret or "").strip()
    if not val:
        return "(not set)"
    if len(val) <= 8:
        return "*" * max(4, len(val) - 2) + val[-2:] if len(val) > 2 else "****"
    return f"{val[:4]}...{val[-4:]}"


def _parse_env_file_fallback(env_path: Path) -> None:
    """Minimal safe .env parser used if python-dotenv is unavailable."""
    try:
        content = env_path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not _ENV_KEY_RE.match(key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key not in os.environ or not os.environ[key].strip():
            os.environ[key] = value


def load_svel_env(cwd: Optional[Path] = None, home_env: Optional[Path] = None) -> List[Path]:
    """
    Load environment configuration from `./.env` and `~/.svel/.env`.

    Explicit shell environment variables always take precedence (`override=False`).
    Returns the list of existing `.env` paths inspected.
    """
    work_dir = cwd or Path.cwd()
    user_env = home_env or SVEL_HOME_ENV
    candidates: List[Path] = [work_dir / ".env", user_env]

    repo_env = Path(__file__).resolve().parent.parent / ".env"
    if repo_env not in candidates:
        candidates.append(repo_env)

    loaded: List[Path] = []
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None  # type: ignore[assignment]

    for path in candidates:
        if not path.is_file():
            continue
        if load_dotenv is not None:
            load_dotenv(dotenv_path=path, override=False)
        else:
            _parse_env_file_fallback(path)
        loaded.append(path)
    return loaded


def _read_provider_key(spec: ProviderSpec) -> str:
    """Return the active environment key for a ProviderSpec (empty if unset or placeholder)."""
    for var in (spec.env_var, *spec.alt_env_vars):
        val = os.environ.get(var, "").strip()
        if _is_usable_key(val):
            return val
    return ""


def detect_configured_providers() -> List[Dict[str, str]]:
    """Return metadata (with masked keys) for all providers currently configured in env."""
    found: List[Dict[str, str]] = []
    for spec in PROVIDER_SPECS:
        raw_key = _read_provider_key(spec)
        if raw_key:
            complex_m, fast_m = get_provider_defaults(spec.provider_id)
            found.append(
                {
                    "provider": spec.provider_id,
                    "display_name": spec.display_name,
                    "env_var": spec.env_var,
                    "masked_key": mask_secret(raw_key),
                    "complex_model": os.environ.get("SVEL_COMPLEX_MODEL") or complex_m,
                    "fast_model": os.environ.get("SVEL_FAST_MODEL") or fast_m,
                }
            )
    return found


def has_configured_api_key() -> bool:
    """Return True if at least one supported BYOK provider API key is present."""
    return len(detect_configured_providers()) > 0


def get_active_runtime_summary() -> Dict[str, str]:
    """Return a display-safe summary of active provider, masked key, and tiered models."""
    configured = detect_configured_providers()
    primary = os.environ.get("SVEL_PRIMARY_PROVIDER", "").strip().lower()
    active_spec = get_provider_spec(primary) if primary else None

    if active_spec and _read_provider_key(active_spec):
        chosen = active_spec
    elif configured:
        chosen = get_provider_spec(configured[0]["provider"])  # type: ignore[assignment]
    else:
        chosen = None

    if chosen is None:
        return {
            "provider": "unconfigured",
            "display_name": "No API Key Configured",
            "masked_key": "(not set)",
            "complex_model": os.environ.get("SVEL_COMPLEX_MODEL", "(auto)"),
            "fast_model": os.environ.get("SVEL_FAST_MODEL", "(auto)"),
        }

    default_complex, default_fast = get_provider_defaults(chosen.provider_id)
    complex_model = (
        os.environ.get("SVEL_COMPLEX_MODEL")
        or os.environ.get("SVEL_MODEL")
        or default_complex
    )
    fast_model = os.environ.get("SVEL_FAST_MODEL") or default_fast
    return {
        "provider": chosen.provider_id,
        "display_name": chosen.display_name,
        "masked_key": mask_secret(_read_provider_key(chosen)),
        "complex_model": complex_model,
        "fast_model": fast_model,
    }


def _sanitize_env_value(value: str) -> str:
    """Reject control/newline characters to prevent .env injection."""
    if any(ch in value for ch in ("\n", "\r", "\x00")):
        raise ValueError("Environment value must not contain newline or null characters.")
    return value.strip()


def save_env_config(
    target: str,
    values: Dict[str, str],
    cwd: Optional[Path] = None,
    home_env: Optional[Path] = None,
) -> Path:
    """
    Safely merge `values` into `~/.svel/.env` (`target='home'`) or `./.env` (`target='local'`).

    Enforces `chmod 0o600` on the target `.env` file (and `0o700` on `~/.svel`).
    """
    if target == "home":
        env_path = home_env or SVEL_HOME_ENV
        env_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(env_path.parent, stat.S_IRWXU)
        except OSError:
            pass
    elif target == "local":
        env_path = (cwd or Path.cwd()) / ".env"
    else:
        raise ValueError(f"Unsupported persistence target: {target!r}")

    sanitized: Dict[str, str] = {}
    for k, v in values.items():
        if not _ENV_KEY_RE.match(k):
            raise ValueError(f"Invalid environment variable name: {k!r}")
        sanitized[k] = _sanitize_env_value(v)

    existing_lines: List[str] = []
    if env_path.is_file():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    updated_keys = set()
    new_lines: List[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in sanitized:
                new_lines.append(f"{key}={sanitized[key]}")
                updated_keys.add(key)
                continue
        new_lines.append(line)

    for key, val in sanitized.items():
        if key not in updated_keys:
            new_lines.append(f"{key}={val}")

    payload = "\n".join(new_lines) + "\n"
    env_path.write_text(payload, encoding="utf-8")
    try:
        os.chmod(env_path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return env_path


def apply_runtime_config(
    provider: str,
    api_key: Optional[str] = None,
    complex_model: Optional[str] = None,
    fast_model: Optional[str] = None,
) -> Dict[str, str]:
    """
    Apply provider, API key, and tiered model routing to `os.environ` and
    the live `backend.llm_manager` runtime if available.
    """
    spec = get_provider_spec(provider)
    if spec is None:
        raise ValueError(f"Unknown provider: {provider!r}")

    default_complex, default_fast = get_provider_defaults(spec.provider_id)
    eff_complex = (complex_model or default_complex).strip()
    eff_fast = (fast_model or default_fast).strip()

    if api_key is not None and api_key.strip():
        clean_key = _sanitize_env_value(api_key)
        os.environ[spec.env_var] = clean_key
        if spec.provider_id == "gemini" and os.environ.get("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = clean_key
    else:
        clean_key = _read_provider_key(spec)

    os.environ["SVEL_PRIMARY_PROVIDER"] = spec.provider_id
    os.environ["SVEL_COMPLEX_MODEL"] = eff_complex
    os.environ["SVEL_MODEL"] = eff_complex
    os.environ["SVEL_FAST_MODEL"] = eff_fast

    try:
        from backend import llm_manager as lm  # type: ignore

        configure_fn = getattr(lm, "configure_runtime", None)
        if callable(configure_fn):
            configure_fn(
                provider=spec.provider_id,
                api_key=clean_key or None,
                complex_model=eff_complex,
                fast_model=eff_fast,
            )
        else:
            get_mgr = getattr(lm, "get_llm_manager", None)
            mgr = get_mgr() if callable(get_mgr) else getattr(lm, "llm_manager", None)
            reconfig = getattr(mgr, "reconfigure", None) if mgr is not None else None
            if callable(reconfig):
                reconfig(
                    provider=spec.provider_id,
                    api_key=clean_key or None,
                    complex_model=eff_complex,
                    fast_model=eff_fast,
                )
    except Exception:
        # Keep CLI resilient when backend optional runtime dependencies are absent
        pass

    return {
        "provider": spec.provider_id,
        "env_var": spec.env_var,
        "complex_model": eff_complex,
        "fast_model": eff_fast,
    }


def _default_input(prompt_text: str) -> str:
    return input(prompt_text)


def _default_secret_input(prompt_text: str, use_rich: bool, console: Any) -> str:
    is_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
    if is_tty:
        if use_rich and Prompt is not None and console is not None:
            return Prompt.ask(prompt_text, password=True, console=console)
        return getpass.getpass(f"{prompt_text}: ")
    return input(f"{prompt_text}: ")


def get_provider_presets(provider_id: str) -> Dict[str, List[str]]:
    """Return preset model lists (`{'complex': [...], 'normal': [...]}`) for a provider."""
    spec = get_provider_spec(provider_id)
    canon_id = spec.provider_id if spec else provider_id.lower().strip()
    default_complex, default_fast = get_provider_defaults(canon_id)
    try:
        from backend import llm_manager as lm  # type: ignore

        defaults = getattr(lm, "PROVIDER_DEFAULT_MODELS", None)
        if isinstance(defaults, dict) and isinstance(defaults.get(canon_id), dict):
            presets = defaults[canon_id].get("presets")
            if isinstance(presets, dict):
                return {
                    "complex": list(presets.get("complex") or [default_complex]),
                    "normal": list(presets.get("normal") or [default_fast]),
                }
    except Exception:
        pass
    return {"complex": [default_complex], "normal": [default_fast]}


def prompt_model_selection(
    provider_id: str,
    console: Any = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[str, str]:
    """
    Prompt user to accept SVEL's Smart Tiered Models (Complex vs Normal)
    or enter custom model IDs.
    """
    default_complex, default_fast = get_provider_defaults(provider_id)
    presets = get_provider_presets(provider_id)
    ask = input_fn or _default_input

    complex_hint = ", ".join(presets["complex"][:3])
    fast_hint = ", ".join(presets["normal"][:3])

    if HAS_RICH and console is not None:
        table = Table(box=box.ROUNDED, border_style="cyan", show_header=True)
        table.add_column("Tier", style="bold cyan")
        table.add_column("Task Routing", style="white")
        table.add_column("Default (Presets)", style="bold green")
        table.add_row(
            "Complex (Frontier)",
            "Hypotheses, decomposition, synthesis, code, consensus",
            f"{default_complex} [dim](presets: {complex_hint})[/]",
        )
        table.add_row(
            "Normal (Fast)",
            "Routing, summarization, fact-checking, QA, queries",
            f"{default_fast} [dim](presets: {fast_hint})[/]",
        )
        console.print(table)
        console.print("[dim]Press Enter to use SVEL tiered auto-routing, or enter custom model IDs.[/]")
    else:
        print(f"\nSmart Tiered Models for {provider_id}:")
        print(f"  Complex (Frontier): {default_complex} (presets: {complex_hint})")
        print(f"  Normal  (Fast):     {default_fast} (presets: {fast_hint})")
        print("Press Enter to use SVEL tiered auto-routing, or type custom model IDs.")

    raw_complex = ask(f"Complex model [{default_complex}]: ").strip()
    complex_model = raw_complex or default_complex

    raw_fast = ask(f"Normal/Fast model [{default_fast}]: ").strip()
    fast_model = raw_fast or default_fast
    return complex_model, fast_model


def run_onboarding(
    console: Any = None,
    input_fn: Optional[Callable[[str], str]] = None,
    secret_fn: Optional[Callable[[str], str]] = None,
    cwd: Optional[Path] = None,
    home_env: Optional[Path] = None,
) -> Optional[Dict[str, str]]:
    """
    Run the interactive terminal onboarding wizard for BYOK setup.

    Returns a dictionary of configured non-secret metadata (provider, models,
    saved_path) or None if cancelled via EOF/KeyboardInterrupt.
    """
    use_rich = HAS_RICH and console is not None
    if console is None and HAS_RICH and Console is not None:
        console = Console()
        use_rich = True

    ask = input_fn or _default_input

    def ask_secret(label: str) -> str:
        if secret_fn is not None:
            return secret_fn(f"{label}: ")
        return _default_secret_input(label, use_rich=use_rich, console=console)

    try:
        if use_rich and Panel is not None:
            console.print(
                Panel.fit(
                    "[bold cyan]SVEL :: Bring Your Own Key (BYOK) & Tiered Model Setup[/]\n"
                    "[white]Enter ONE API key to power both Complex reasoning and Fast routing.[/]\n"
                    "[dim]Keys are masked and never logged or committed to git.[/]",
                    border_style="cyan",
                )
            )
            prov_table = Table(box=box.SIMPLE, show_header=True)
            prov_table.add_column("#", style="bold cyan", width=3)
            prov_table.add_column("Provider", style="bold white")
            prov_table.add_column("Env Var", style="dim")
            prov_table.add_column("Default Tiered Models (Complex / Normal)", style="green")
            for spec in PROVIDER_SPECS:
                c_mod, f_mod = get_provider_defaults(spec.provider_id)
                prov_table.add_row(
                    spec.index,
                    spec.display_name,
                    spec.env_var,
                    f"{c_mod} / {f_mod}",
                )
            console.print(prov_table)
        else:
            print("\n=== SVEL :: BYOK & Smart Tiered Model Setup ===")
            for spec in PROVIDER_SPECS:
                c_mod, f_mod = get_provider_defaults(spec.provider_id)
                print(f"  {spec.index}. {spec.display_name} ({spec.env_var}) [{c_mod} / {f_mod}]")

        spec: Optional[ProviderSpec] = None
        for _ in range(3):
            choice = ask("Select provider [1-5] (default 1 - NVIDIA NIM): ").strip() or "1"
            spec = get_provider_spec(choice)
            if spec is not None:
                break
            msg = f"Invalid provider selection: {choice!r}. Please choose 1-5."
            console.print(f"[red]{msg}[/]") if use_rich else print(msg)

        if spec is None:
            return None

        existing_key = _read_provider_key(spec)
        key_prompt = (
            f"Paste {spec.display_name} API key ({spec.env_var})"
            + (f" [Enter keeps {mask_secret(existing_key)}]" if existing_key else "")
        )
        api_key = ""
        for _ in range(3):
            entered = ask_secret(key_prompt).strip()
            if entered:
                api_key = entered
                break
            if existing_key:
                api_key = existing_key
                break
            err = f"An API key for {spec.display_name} is required (or use --dry-run / --verify-only)."
            console.print(f"[yellow]{err}[/]") if use_rich else print(err)

        if not api_key:
            return None

        complex_model, fast_model = prompt_model_selection(
            spec.provider_id,
            console=console if use_rich else None,
            input_fn=ask,
        )

        if use_rich:
            console.print(
                "\n[bold]Where should SVEL store your configuration?[/]\n"
                "  [cyan]1.[/] ~/.svel/.env  (chmod 600, reusable across workspaces)\n"
                "  [cyan]2.[/] ./.env        (project-local, gitignored)\n"
                "  [cyan]3.[/] Session-only  (in memory for this process only)"
            )
        else:
            print("\nWhere should SVEL store your configuration?")
            print("  1. ~/.svel/.env (chmod 600, global)")
            print("  2. ./.env (project-local, gitignored)")
            print("  3. Session-only (in memory)")

        save_choice = ask("Storage choice [1/2/3] (default 1): ").strip() or "1"
        saved_location = "session-only (memory)"
        saved_path: Optional[Path] = None

        env_payload = {
            spec.env_var: api_key,
            "SVEL_PRIMARY_PROVIDER": spec.provider_id,
            "SVEL_COMPLEX_MODEL": complex_model,
            "SVEL_MODEL": complex_model,
            "SVEL_FAST_MODEL": fast_model,
        }
        if spec.provider_id == "nvidia":
            env_payload["SVEL_THINKING_EFFORT"] = "low"
            os.environ["SVEL_THINKING_EFFORT"] = "low"
        if save_choice in ("1", "home", "~/.svel/.env"):
            saved_path = save_env_config("home", env_payload, cwd=cwd, home_env=home_env)
            saved_location = str(saved_path)
        elif save_choice in ("2", "local", "./.env", ".env"):
            saved_path = save_env_config("local", env_payload, cwd=cwd, home_env=home_env)
            saved_location = str(saved_path)

        applied = apply_runtime_config(
            provider=spec.provider_id,
            api_key=api_key,
            complex_model=complex_model,
            fast_model=fast_model,
        )

        summary_msg = (
            f"Configured {spec.display_name} ({mask_secret(api_key)}) | "
            f"Complex: {applied['complex_model']} | Normal: {applied['fast_model']} | "
            f"Saved: {saved_location}"
        )
        if use_rich:
            console.print(f"[bold green]OK[/] {summary_msg}")
        else:
            print(f"[OK] {summary_msg}")

        return {
            "provider": spec.provider_id,
            "display_name": spec.display_name,
            "masked_key": mask_secret(api_key),
            "complex_model": applied["complex_model"],
            "fast_model": applied["fast_model"],
            "saved_location": saved_location,
        }
    except (EOFError, KeyboardInterrupt):
        if use_rich:
            console.print("\n[yellow]Setup cancelled.[/]")
        else:
            print("\nSetup cancelled.")
        return None
