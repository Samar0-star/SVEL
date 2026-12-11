"""Unit and integration tests for SVEL BYOK tiered routing, Dec 2026 presets, and svel CLI."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend.llm_manager as lm  # noqa: E402
from backend.llm_manager import (  # noqa: E402
    COMPLEX_TASKS,
    MODEL_TIERS,
    NORMAL_TASKS,
    PROVIDER_DEFAULT_MODELS,
    LLMManager,
    configure_runtime,
    get_model,
)
from svel import cli as svel_cli  # noqa: E402
from svel import onboarding as svel_onboarding  # noqa: E402

_ALL_KEY_VARS = (
    "NVIDIA_API_KEY",
    "NVIDIA_NIM_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENROUTER_API_KEYS",
    "SVEL_PRIMARY_PROVIDER",
    "SVEL_COMPLEX_MODEL",
    "SVEL_FAST_MODEL",
    "SVEL_NORMAL_MODEL",
    "SVEL_MODEL",
    "SVEL_THINKING_EFFORT",
    "SVEL_GEMINI_SDK",
)


@pytest.fixture(autouse=True)
def isolated_byok_env(monkeypatch, tmp_path):
    """Isolate BYOK environment variables, home `.svel/.env`, and global llm_manager state."""
    saved_env: Dict[str, str] = {k: os.environ[k] for k in _ALL_KEY_VARS if k in os.environ}
    for var in _ALL_KEY_VARS:
        monkeypatch.delenv(var, raising=False)

    fake_home_dir = tmp_path / "home_svel"
    fake_home_env = fake_home_dir / ".env"
    monkeypatch.setattr(svel_onboarding, "SVEL_HOME_DIR", fake_home_dir)
    monkeypatch.setattr(svel_onboarding, "SVEL_HOME_ENV", fake_home_env)
    monkeypatch.setattr(lm, "_response_cache", lm.ResponseCache())
    monkeypatch.chdir(tmp_path)

    configure_runtime(provider=None, api_key=None, complex_model="", fast_model="")
    yield tmp_path

    for var in _ALL_KEY_VARS:
        os.environ.pop(var, None)
    for k, v in saved_env.items():
        os.environ[k] = v
    configure_runtime(provider=None, api_key=None, complex_model="", fast_model="")


# =============================================================================
# 1. LLMManager.health() & ZERO-KEY BEHAVIOR
# =============================================================================
def test_llm_manager_health_degraded_when_zero_keys_configured():
    """LLMManager.health() must report degraded/unconfigured when zero usable API keys exist."""
    mgr = LLMManager()
    health = mgr.health()

    assert health["status"] == "degraded"
    assert health["configured"] is False
    assert health["primary_provider"] == "none"
    assert health["active_model"] == "none"
    assert health["available_providers"] == []
    assert all(status == "not_configured" for status in health["providers"].values())

    err_res = mgr.run("Test prompt without keys", use_cache=False)
    assert "error" in err_res
    assert "No LLM provider API key is configured" in err_res["error"]


def test_llm_manager_health_ignores_placeholder_keys(monkeypatch):
    """Placeholder template values like your_api_key_here must never mark health() as ok."""
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder_key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "replace_me_openrouter")

    mgr = LLMManager()
    health = mgr.health()
    assert health["status"] == "degraded"
    assert health["configured"] is False
    assert health["available_providers"] == []


# =============================================================================
# 2. SINGLE-KEY TIERED ROUTING & LATE-2026 PRESETS
# =============================================================================
@pytest.mark.parametrize(
    "provider,env_var,expected_complex,expected_normal",
    [
        ("nvidia", "NVIDIA_API_KEY", "moonshotai/kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro"),
        ("openai", "OPENAI_API_KEY", "gpt-6.2-sol", "gpt-6.2-sol"),
        ("anthropic", "ANTHROPIC_API_KEY", "claude-opus-5-5", "claude-sonnet-5-5"),
        ("gemini", "GEMINI_API_KEY", "gemini-4-hydrogen", "gemini-4-hydrogen"),
        ("gemini", "GOOGLE_API_KEY", "gemini-4-hydrogen", "gemini-4-hydrogen"),
        ("openrouter", "OPENROUTER_API_KEY", "openai/gpt-6.2-sol", "google/gemini-4-hydrogen"),
    ],
)
def test_single_key_tiered_routing_all_providers(
    monkeypatch, provider, env_var, expected_complex, expected_normal
):
    """Entering ONE key from any provider must route complex vs normal tasks to that provider's tiers."""
    monkeypatch.setenv(env_var, f"test-token-{provider}-123456")

    mgr = configure_runtime()
    health = mgr.health()
    assert health["status"] == "ok"
    assert health["configured"] is True
    assert health["primary_provider"] == provider
    assert provider in health["available_providers"]

    for task in COMPLEX_TASKS:
        assert mgr.get_model(task) == expected_complex, f"Complex task {task} mismatch for {provider}"
        assert get_model(task) == expected_complex

    for task in NORMAL_TASKS:
        assert mgr.get_model(task) == expected_normal, f"Normal task {task} mismatch for {provider}"
        assert get_model(task) == expected_normal


def test_dec_2026_model_presets_and_custom_overrides(monkeypatch):
    """Verify all 5 supported providers, official frontier defaults, and custom overrides."""
    assert lm.SUPPORTED_PROVIDERS == ("nvidia", "anthropic", "gemini", "openai", "openrouter")
    assert len(svel_onboarding.PROVIDER_SPECS) == 5
    assert [spec.provider_id for spec in svel_onboarding.PROVIDER_SPECS] == [
        "nvidia",
        "anthropic",
        "gemini",
        "openai",
        "openrouter",
    ]
    assert set(MODEL_TIERS["providers"].keys()) == {"nvidia", "openai", "anthropic", "gemini", "openrouter"}

    assert PROVIDER_DEFAULT_MODELS["nvidia"]["complex"] == "moonshotai/kimi-k3.1-pro"
    assert PROVIDER_DEFAULT_MODELS["nvidia"]["normal"] == "moonshotai/kimi-k3.1-pro"
    assert PROVIDER_DEFAULT_MODELS["nvidia"]["thinking_effort"] == "low"
    assert PROVIDER_DEFAULT_MODELS["openai"]["complex"] == "gpt-6.2-sol"
    assert PROVIDER_DEFAULT_MODELS["openai"]["normal"] == "gpt-6.2-sol"
    assert PROVIDER_DEFAULT_MODELS["anthropic"]["complex"] == "claude-opus-5-5"
    assert PROVIDER_DEFAULT_MODELS["anthropic"]["normal"] == "claude-sonnet-5-5"
    assert PROVIDER_DEFAULT_MODELS["gemini"]["complex"] == "gemini-4-hydrogen"
    assert PROVIDER_DEFAULT_MODELS["gemini"]["normal"] == "gemini-4-hydrogen"
    assert "gpt-6.2-sol" in PROVIDER_DEFAULT_MODELS["openai"]["presets"]["complex"]
    assert "claude-opus-5-5" in PROVIDER_DEFAULT_MODELS["anthropic"]["presets"]["complex"]
    assert "claude-sonnet-5-5" in PROVIDER_DEFAULT_MODELS["anthropic"]["presets"]["normal"]
    assert "gemini-4-hydrogen" in PROVIDER_DEFAULT_MODELS["gemini"]["presets"]["complex"]
    assert "gemini-3.8-flash" in PROVIDER_DEFAULT_MODELS["gemini"]["presets"]["normal"]
    assert "moonshotai/kimi-k3.1-pro" in PROVIDER_DEFAULT_MODELS["nvidia"]["presets"]["complex"]
    assert "openai/gpt-6.2-sol" in PROVIDER_DEFAULT_MODELS["openrouter"]["presets"]["complex"]
    assert "google/gemini-4-hydrogen" in PROVIDER_DEFAULT_MODELS["openrouter"]["presets"]["normal"]

    # Custom overrides via env vars
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-999999")
    monkeypatch.setenv("SVEL_COMPLEX_MODEL", "gpt-6.2-astra")
    monkeypatch.setenv("SVEL_FAST_MODEL", "gpt-4o-mini")
    mgr = configure_runtime()
    assert mgr.get_model("hypothesis_generation") == "gpt-6.2-astra"
    assert mgr.get_model("routing") == "gpt-4o-mini"

    # Runtime .reconfigure() switching provider and custom models (including dotted->hyphen normalization)
    mgr.reconfigure(
        provider="anthropic",
        api_key="ant-test-key-888888",
        complex_model="claude-opus-5.5",
        fast_model="claude-haiku-5.5",
    )
    assert mgr.provider == "anthropic"
    assert mgr.get_model("deep_synthesis") == "claude-opus-5-5"
    assert mgr.get_model("summarization") == "claude-haiku-5-5"
    assert lm.normalize_anthropic_model_id("claude-fable-5.2") == "claude-fable-5-2"
    assert lm.normalize_anthropic_model_id("anthropic/claude-fable-5.2") == "anthropic/claude-fable-5.2"

    with pytest.raises(ValueError):
        mgr.reconfigure(provider="unsupported_vendor")


def test_svel_primary_provider_precedence(monkeypatch):
    """SVEL_PRIMARY_PROVIDER selects the active provider when multiple keys are present."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-111111")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key-222222")
    monkeypatch.setenv("SVEL_PRIMARY_PROVIDER", "gemini")

    mgr = LLMManager()
    assert mgr.provider == "gemini"
    assert mgr.get_model("hypothesis_generation") == "gemini-4-hydrogen"
    assert mgr.get_model("qa") == "gemini-4-hydrogen"


# =============================================================================
# 3. PROVIDER DISPATCH, GOOGLE_API_KEY & 404 FALLBACK
# =============================================================================
def test_gemini_dispatch_honors_google_api_key_and_gemini_api_key(monkeypatch):
    """_call_gemini and LLMManager.run() must accept GOOGLE_API_KEY as well as GEMINI_API_KEY."""
    recorded_keys: List[str] = []
    recorded_models: List[str] = []

    fake_client = MagicMock()

    def fake_generate_content(model, contents, config=None):
        recorded_models.append(model)
        return SimpleNamespace(text="gemini-ok")

    fake_client.models.generate_content.side_effect = fake_generate_content

    def fake_client_ctor(api_key):
        recorded_keys.append(api_key)
        return fake_client

    fake_types = SimpleNamespace(GenerateContentConfig=lambda **kw: kw)
    fake_genai = SimpleNamespace(Client=fake_client_ctor, types=fake_types)
    fake_google = SimpleNamespace(genai=fake_genai)

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setenv("SVEL_GEMINI_SDK", "genai")

    # Case A: only GOOGLE_API_KEY set
    monkeypatch.setenv("GOOGLE_API_KEY", "google-only-key-123456")
    mgr = configure_runtime()
    res_a = mgr.run("Summarize thermodynamic bound", task="summarization", use_cache=False)
    assert res_a["text"] == "gemini-ok"
    assert res_a["provider"] == "gemini"
    assert res_a["model_used"] == "gemini-4-hydrogen"
    assert recorded_keys[-1] == "google-only-key-123456"
    assert recorded_models[-1] == "gemini-4-hydrogen"

    # Case B: only GEMINI_API_KEY set, complex task
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-only-key-654321")
    mgr = configure_runtime()
    res_b = mgr.run("Derive Lyapunov spectrum", task="hypothesis_generation", use_cache=False)
    assert res_b["text"] == "gemini-ok"
    assert res_b["model_used"] == "gemini-4-hydrogen"
    assert recorded_keys[-1] == "gemini-only-key-654321"
    assert recorded_models[-1] == "gemini-4-hydrogen"

    # Case C: legacy google.generativeai SDK also honors GOOGLE_API_KEY
    legacy_keys: List[str] = []
    legacy_models: List[str] = []

    class FakeLegacyModel:
        def __init__(self, model_name, generation_config=None, system_instruction=None):
            legacy_models.append(model_name)

        def generate_content(self, contents):
            return SimpleNamespace(text="legacy-gemini-ok")

    fake_legacy = SimpleNamespace(
        configure=lambda api_key: legacy_keys.append(api_key),
        GenerativeModel=FakeLegacyModel,
        types=SimpleNamespace(GenerationConfig=lambda **kw: kw),
    )
    fake_google.generativeai = fake_legacy
    monkeypatch.setitem(sys.modules, "google.generativeai", fake_legacy)
    monkeypatch.setenv("SVEL_GEMINI_SDK", "legacy")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "legacy-google-key-778899")
    mgr = configure_runtime()
    res_c = mgr.run("Summarize paper", task="summarization", use_cache=False)
    assert res_c.get("text") == "legacy-gemini-ok", res_c
    assert legacy_keys[-1] == "legacy-google-key-778899"
    assert legacy_models[-1] == "gemini-4-hydrogen"


def test_openrouter_dispatch_and_404_model_fallback(monkeypatch):
    """OpenRouter uses openrouter.ai/api/v1 and LLMManager falls back on 404 model_not_found."""
    seen_calls: List[Dict[str, str]] = []

    class FakeModelNotFound(Exception):
        status_code = 404

    class FakeCompletions:
        def __init__(self, base_url):
            self.base_url = base_url

        def create(self, **params):
            seen_calls.append({"model": params["model"], "base_url": str(self.base_url)})
            if params["model"] == "openai/gpt-6.2-sol":
                raise FakeModelNotFound("404 model_not_found")
            msg = SimpleNamespace(content="fallback-ok", reasoning_content=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    class FakeOpenAI:
        def __init__(self, api_key, base_url=None, default_headers=None):
            self.chat = SimpleNamespace(completions=FakeCompletions(base_url))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI, AsyncOpenAI=FakeOpenAI))
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key-777777")

    mgr = configure_runtime()
    res = mgr.run("Synthesize findings", task="deep_synthesis", use_cache=False)

    assert res["text"] == "fallback-ok"
    assert res["provider"] == "openrouter"
    assert len(seen_calls) == 2
    assert seen_calls[0]["model"] == "openai/gpt-6.2-sol"
    assert seen_calls[0]["base_url"] == "https://openrouter.ai/api/v1"
    assert seen_calls[1]["model"] != "openai/gpt-6.2-sol"


def test_nvidia_nim_kimi_low_thinking_streaming_dispatch(monkeypatch, tmp_path, capsys):
    """NVIDIA NIM routes moonshotai/kimi-k3.1-pro via integrate.api.nvidia.com/v1 with low thinking + SSE streaming."""
    seen_calls: List[Dict[str, object]] = []

    class FakeCompletions:
        def __init__(self, base_url, timeout):
            self.base_url = base_url
            self.timeout = timeout

        def create(self, **params):
            seen_calls.append({"base_url": self.base_url, "timeout": self.timeout, **params})
            chunks = [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content="step1 ", content=None))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content="kimi-"))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content="ok"))]),
            ]
            return iter(chunks)

    class FakeOpenAI:
        def __init__(self, api_key, base_url=None, default_headers=None, timeout=None):
            self.chat = SimpleNamespace(completions=FakeCompletions(base_url, timeout))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI, AsyncOpenAI=FakeOpenAI))
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia-key-123456")

    mgr = configure_runtime()
    res = mgr.run("Verify pendulum conservation law", task="hypothesis_generation", use_cache=False)

    assert res["text"] == "kimi-ok"
    assert res["thinking"] == "step1 "
    assert res["provider"] == "nvidia"
    assert res["model_used"] == "moonshotai/kimi-k3.1-pro"
    assert res["reasoning_effort"] == "low"
    assert len(seen_calls) == 1
    assert seen_calls[0]["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert seen_calls[0]["model"] == "moonshotai/kimi-k3.1-pro"
    assert seen_calls[0]["reasoning_effort"] == "low"
    assert seen_calls[0]["stream"] is True

    # Onboarding option "1" -> NVIDIA NIM selects moonshotai/kimi-k3.1-pro + low thinking
    nv_secret = "test-nv-onboarding-key-4455"
    nv_inputs = iter(["1", "", "", "3"])
    nv_res = svel_onboarding.run_onboarding(
        console=None,
        input_fn=lambda _prompt: next(nv_inputs),
        secret_fn=lambda _prompt: nv_secret,
        cwd=tmp_path,
        home_env=tmp_path / "unused_nv_home" / ".env",
    )
    nv_out = capsys.readouterr().out
    assert nv_secret not in nv_out
    assert nv_res is not None
    assert nv_res["provider"] == "nvidia"
    assert nv_res["complex_model"] == "moonshotai/kimi-k3.1-pro"
    assert nv_res["fast_model"] == "moonshotai/kimi-k3.1-pro"
    assert os.environ.get("SVEL_THINKING_EFFORT") == "low"


# =============================================================================
# 4. SVEL CLI INTERACTIVE ONBOARDING WIZARD & SLASH COMMANDS
# =============================================================================
def test_svel_onboarding_wizard_masks_secrets_and_sets_chmod_600(tmp_path, capsys):
    """Interactive onboarding saves key to ~/.svel/.env with 0600 perms and never prints raw key."""
    raw_secret = "test-ant-secret-never-leak-987654321"
    inputs = iter(
        [
            "2",  # Anthropic
            "claude-opus-5-5",  # custom complex model
            "",  # Enter -> default fast model (claude-sonnet-5-5)
            "1",  # save to ~/.svel/.env
        ]
    )

    result = svel_onboarding.run_onboarding(
        console=None,
        input_fn=lambda _prompt: next(inputs),
        secret_fn=lambda _prompt: raw_secret,
        cwd=tmp_path,
        home_env=svel_onboarding.SVEL_HOME_ENV,
    )

    captured = capsys.readouterr()
    combined_out = captured.out + captured.err
    assert raw_secret not in combined_out
    assert "test...4321" in combined_out

    assert result is not None
    assert result["provider"] == "anthropic"
    assert result["complex_model"] == "claude-opus-5-5"
    assert result["fast_model"] == "claude-sonnet-5-5"

    saved_env = Path(result["saved_location"])
    assert saved_env.is_file()
    mode = stat.S_IMODE(saved_env.stat().st_mode)
    assert mode == 0o600
    assert f"ANTHROPIC_API_KEY={raw_secret}" in saved_env.read_text(encoding="utf-8")

    # Session-only option ('3') should not create ./.env
    session_inputs = iter(["4", "", "", "3"])
    session_secret = "sk-openai-session-only-44556677"
    session_res = svel_onboarding.run_onboarding(
        console=None,
        input_fn=lambda _prompt: next(session_inputs),
        secret_fn=lambda _prompt: session_secret,
        cwd=tmp_path,
        home_env=tmp_path / "unused_home" / ".env",
    )
    session_out = capsys.readouterr().out
    assert session_secret not in session_out
    assert session_res is not None
    assert session_res["provider"] == "openai"
    assert session_res["saved_location"] == "session-only (memory)"
    assert not (tmp_path / ".env").exists()


def test_svel_cli_slash_commands_model_keys_doctor_verify_exit(monkeypatch, tmp_path, capsys):
    """Verify /keys, /model, /doctor, /verify, /status, /help, and /exit in interactive handler."""
    state = svel_cli.SessionState()

    # /keys sets Google Gemini key in session-only mode
    key_inputs = iter(["3", "", "", "3"])
    gemini_secret = "test-gem-key-for-slash-keys-123456"
    assert svel_cli.handle_slash_command(
        "/keys",
        state=state,
        console=None,
        input_fn=lambda _p: next(key_inputs),
        secret_fn=lambda _p: gemini_secret,
    )
    out_keys = capsys.readouterr().out
    assert gemini_secret not in out_keys
    assert "gemini" in out_keys.lower()
    assert os.environ.get("GEMINI_API_KEY") == gemini_secret

    # /model direct update
    assert svel_cli.handle_slash_command("/model gemini-4-neon gemini-4-flash", state=state, console=None)
    out_model = capsys.readouterr().out
    assert "gemini-4-neon" in out_model
    assert "gemini-4-flash" in out_model
    assert lm.get_llm_manager().get_model("deep_synthesis") == "gemini-4-neon"
    assert lm.get_llm_manager().get_model("routing") == "gemini-4-flash"

    # /model interactive prompt
    model_inputs = iter(["gemini-2.5-pro", "gemini-2.5-flash"])
    assert svel_cli.handle_slash_command(
        "/model",
        state=state,
        console=None,
        input_fn=lambda _p: next(model_inputs),
    )
    assert lm.get_llm_manager().get_model("hypothesis_generation") == "gemini-2.5-pro"
    assert lm.get_llm_manager().get_model("qa") == "gemini-2.5-flash"

    # /doctor
    assert svel_cli.handle_slash_command("/doctor", state=state, console=None)
    out_doc = capsys.readouterr().out
    assert "SVEL Doctor Diagnostics" in out_doc
    assert "Reality Constraints: OK" in out_doc

    # /status & /help
    assert svel_cli.handle_slash_command("/status", state=state, console=None)
    assert svel_cli.handle_slash_command("/help", state=state, console=None)
    capsys.readouterr()

    # /verify on impossible over-unity claim
    assert svel_cli.handle_slash_command(
        "/verify Over-unity engine with 108% efficiency at 500K/300K",
        state=state,
        console=None,
    )
    out_ver = capsys.readouterr().out
    assert "KILLED" in out_ver

    # /exit
    assert svel_cli.handle_slash_command("/exit", state=state, console=None) is False


# =============================================================================
# 5. ONE-SHOT --dry-run, DOCTOR, VERIFY & ORCHESTRATOR SMOKE TESTS
# =============================================================================
def test_svel_oneshot_dry_run_generates_notebook_and_dossier(tmp_path, capsys):
    """One-shot `svel ... --dry-run --stream` executes without API keys and creates .ipynb + .md/.json."""
    exit_code = svel_cli.main(
        [
            "LaH10 hydride superconductor at 170 GPa exhibiting zero resistance below 250 K",
            "--domain",
            "physics",
            "--hours",
            "0.5",
            "--cycles",
            "2",
            "--dry-run",
            "--stream",
        ]
    )
    assert exit_code == 0

    out = capsys.readouterr().out
    assert "Jupyter Notebook (.ipynb):" in out
    assert "Epistemic Dossier (.md):" in out

    notebooks = list((tmp_path / "reports").rglob("*.ipynb"))
    dossiers_md = list((tmp_path / "reports").rglob("*.md"))
    dossiers_json = list((tmp_path / "reports").rglob("*.json"))
    assert len(notebooks) >= 1
    assert len(dossiers_md) >= 1
    assert len(dossiers_json) >= 1

    nb_data = json.loads(notebooks[0].read_text(encoding="utf-8"))
    assert "cells" in nb_data and len(nb_data["cells"]) >= 1


def test_svel_oneshot_live_orchestrator_wiring_smoke(monkeypatch, tmp_path, capsys):
    """One-shot `svel` wires DeepResearchOrchestrator cleanly and prints notebook + dossier paths."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-orchestrator-123456")

    nb_file = tmp_path / "reports" / "mock_master.ipynb"
    md_file = tmp_path / "reports" / "mock_dossier.md"
    json_file = tmp_path / "reports" / "mock_dossier.json"
    nb_file.parent.mkdir(parents=True, exist_ok=True)
    nb_file.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}', encoding="utf-8")
    md_file.write_text("# Mock Dossier\n", encoding="utf-8")
    json_file.write_text('{"status": "ok"}\n', encoding="utf-8")

    captured_init: Dict[str, object] = {}

    class StubOrchestrator:
        def __init__(self, **kwargs):
            captured_init.update(kwargs)
            self.session = SimpleNamespace(
                artifacts=[
                    {"type": "jupyter_notebook_master", "path": str(nb_file)},
                    {
                        "type": "epistemic_discovery_dossier",
                        "markdown_path": str(md_file),
                        "json_path": str(json_file),
                    },
                ]
            )

        async def run_async(self, resume=False):
            cb = captured_init.get("on_progress")
            if callable(cb):
                cb({"phase": "SYNTHESIS", "message": "Mock cycle completed"})
            return {"status": "completed"}

    import backend.orchestration.deep_research_orchestrator as orch_mod

    monkeypatch.setattr(orch_mod, "DeepResearchOrchestrator", StubOrchestrator)

    code = svel_cli.main(
        [
            "Test scientific hypothesis",
            "--domain",
            "biology",
            "--hours",
            "1.5",
            "--cycles",
            "3",
            "--stream",
        ]
    )
    assert code == 0
    assert captured_init["research_question"] == "Test scientific hypothesis"
    assert captured_init["domain"] == "biology"
    assert captured_init["runtime_hours"] == 1.5
    assert captured_init["max_cycles"] == 3

    out = capsys.readouterr().out
    assert str(nb_file) in out
    assert str(md_file) in out
    assert str(json_file) in out


def test_svel_subcommands_doctor_and_verify(capsys):
    """`svel doctor` and `svel verify` exit 0 cleanly without requiring any API key."""
    assert svel_cli.main(["doctor", "--stream"]) == 0
    doc_out = capsys.readouterr().out
    assert "SVEL Doctor Diagnostics" in doc_out

    assert svel_cli.main(["verify", str(REPO_ROOT / "backend" / "sandbox" / "ast_inspector.py"), "--stream"]) == 0
    ver_out = capsys.readouterr().out
    assert "PASS" in ver_out


def test_svel_scoreboard_cli_renders_json_report(tmp_path, capsys):
    """`run_scoreboard_cli` formats scoreboard summary cleanly in plain-text stream mode."""
    sample = {
        "headline": "We tested 4 frontier LLMs on 48 scientific claims.",
        "totals": {"claims_tested": 48, "hallucinations": 12, "hallucination_rate_pct": 25.0, "svel_caught": 12, "svel_catch_rate_pct": 100.0},
        "models": [
            {
                "model_id": "gemini-3-flash-preview",
                "display_name": "Gemini 3 Flash Preview",
                "lab": "Google",
                "claims_tested": 12,
                "hallucinations": 3,
                "hallucination_rate_pct": 25.0,
                "svel_caught": 3,
                "svel_catch_rate_pct": 100.0,
                "false_positives": 0,
                "avg_latency_s": 6.5,
            }
        ],
    }
    report = tmp_path / "scoreboard_results.json"
    report.write_text(json.dumps(sample), encoding="utf-8")

    code = svel_cli.run_scoreboard_cli(live=False, results_path=report, console=None)
    assert code == 0
    out = capsys.readouterr().out
    assert "SVEL Frontier LLM Hallucination Scoreboard" in out
    assert "Gemini 3 Flash Preview" in out
    assert svel_cli.run_scoreboard_cli(live=False, results_path=tmp_path / "missing.json", console=None) == 1
