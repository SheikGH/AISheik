"""Staging and Production secret checks. An unset AI_ENVIRONMENT stays unrestricted."""

import json
from pathlib import Path

import pytest

from app.deployment_secrets import ensure_deployment_secrets

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BROWSER_KEY = "staging-browser-key-not-a-sample-value-01"
_INTERNAL_KEY = "staging-internal-key-not-a-sample-value-2"


def _development_internal_key() -> str:
    path = _REPO_ROOT / "backend" / "src" / "ECommerce.API" / "appsettings.Development.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["InternalAiJwt"]["Key"]


def _example_langsmith_key() -> str:
    example = _REPO_ROOT / "ai-service" / ".env.example"
    for line in example.read_text(encoding="utf-8").splitlines():
        if line.startswith("LANGSMITH_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise AssertionError("LANGSMITH_API_KEY is missing from .env.example")


def _deployed(monkeypatch, environment: str, **values: str) -> None:
    monkeypatch.setenv("AI_ENVIRONMENT", environment)
    monkeypatch.setenv("INTERNAL_AI_JWT_KEY", values.get("INTERNAL_AI_JWT_KEY", _INTERNAL_KEY))
    monkeypatch.setenv("LANGSMITH_TRACING", values.get("LANGSMITH_TRACING", "false"))
    monkeypatch.setenv("LANGSMITH_API_KEY", values.get("LANGSMITH_API_KEY", ""))
    for name in (
        "AGENT_TOOL_EXECUTION_ENABLED",
        "AGENT_HITL_ENABLED",
        "AGENT_LIVE_WRITES_ENABLED",
    ):
        monkeypatch.setenv(name, values.get(name, "false"))


def test_unset_environment_does_not_check_secrets(monkeypatch):
    monkeypatch.delenv("AI_ENVIRONMENT", raising=False)
    monkeypatch.setenv("INTERNAL_AI_JWT_KEY", "")

    ensure_deployment_secrets()


def test_production_rejects_the_development_internal_key(monkeypatch):
    _deployed(monkeypatch, "production", INTERNAL_AI_JWT_KEY=_development_internal_key())

    with pytest.raises(RuntimeError, match="Development secret"):
        ensure_deployment_secrets()


def test_production_rejects_langsmith(monkeypatch):
    _deployed(
        monkeypatch,
        "production",
        LANGSMITH_TRACING="true",
        LANGSMITH_API_KEY="production-must-not-have-a-key",
    )

    with pytest.raises(RuntimeError, match="LangSmith stays off"):
        ensure_deployment_secrets()


def test_production_rejects_enabled_agent_writes(monkeypatch):
    _deployed(monkeypatch, "production", AGENT_LIVE_WRITES_ENABLED="true")

    with pytest.raises(RuntimeError, match="AGENT_LIVE_WRITES_ENABLED"):
        ensure_deployment_secrets()


def test_staging_rejects_the_langsmith_sample(monkeypatch):
    _deployed(
        monkeypatch,
        "staging",
        LANGSMITH_TRACING="true",
        LANGSMITH_API_KEY=_example_langsmith_key(),
    )

    with pytest.raises(RuntimeError, match="Development sample"):
        ensure_deployment_secrets()


def test_staging_accepts_a_distinct_internal_key_without_tracing(monkeypatch):
    _deployed(monkeypatch, "staging")

    ensure_deployment_secrets()


def test_browser_key_is_not_accepted_as_the_internal_key(monkeypatch):
    _deployed(monkeypatch, "staging", INTERNAL_AI_JWT_KEY=_BROWSER_KEY)

    # The browser sample above is a valid unique secret. This case uses the
    # retired browser key read from Development settings.
    development = json.loads(
        (_REPO_ROOT / "backend" / "src" / "ECommerce.API" / "appsettings.Development.json").read_text(
            encoding="utf-8"
        )
    )
    monkeypatch.setenv("INTERNAL_AI_JWT_KEY", development["Jwt"]["Key"])

    with pytest.raises(RuntimeError, match="Development secret"):
        ensure_deployment_secrets()
