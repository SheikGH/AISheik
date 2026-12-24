"""
Deferred Phase 8 — dependency cooldown unit tests.

Default OFF. No Ollama/MCP subprocess required.
"""

import time

import pytest

from app.observability.cooldown import (
    is_cooled_down,
    note_dependency_failure,
    note_dependency_success,
    remaining_cooldown_seconds,
    reset_cooldowns_for_tests,
)
from app.services.exceptions import McpUnavailableError, OllamaConnectionError
from app.services.langchain_service import ask_langchain
from app.services.mcp_client import run_with_mcp_tools


@pytest.fixture(autouse=True)
def _reset_cooldown_state():
    reset_cooldowns_for_tests()
    yield
    reset_cooldowns_for_tests()


def test_cooldown_disabled_by_default_ignores_failures(monkeypatch):
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_ENABLED", False)
    note_dependency_failure("ollama")
    note_dependency_failure("ollama")
    note_dependency_failure("ollama")
    assert is_cooled_down("ollama") is False
    assert remaining_cooldown_seconds("ollama") == 0.0


def test_cooldown_opens_after_threshold_and_clears_on_success(monkeypatch):
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_ENABLED", True)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD", 2)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_SECONDS", 5.0)

    note_dependency_failure("mcp")
    assert is_cooled_down("mcp") is False

    note_dependency_failure("mcp")
    assert is_cooled_down("mcp") is True
    assert remaining_cooldown_seconds("mcp") > 0.0

    note_dependency_success("mcp")
    assert is_cooled_down("mcp") is False


def test_cooldown_expires_after_window(monkeypatch):
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_ENABLED", True)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD", 1)
    # Implementation floors window at 1.0s — patch helper for a fast expiry check
    monkeypatch.setattr("app.observability.cooldown._window_seconds", lambda: 0.05)

    note_dependency_failure("ollama")
    assert is_cooled_down("ollama") is True
    time.sleep(0.08)
    assert is_cooled_down("ollama") is False


@pytest.mark.asyncio
async def test_ask_langchain_short_circuits_when_cooled_down(monkeypatch):
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_ENABLED", True)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD", 1)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_SECONDS", 30.0)
    note_dependency_failure("ollama")

    with pytest.raises(OllamaConnectionError, match="cooldown"):
        await ask_langchain([], "hello")


@pytest.mark.asyncio
async def test_mcp_short_circuits_when_cooled_down(monkeypatch):
    monkeypatch.setattr("app.config.MCP_ENABLED", True)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_ENABLED", True)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD", 1)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_SECONDS", 30.0)
    note_dependency_failure("mcp")

    async def boom(_tools):
        raise AssertionError("MCP session should not open during cooldown")

    with pytest.raises(McpUnavailableError, match="temporarily unavailable"):
        await run_with_mcp_tools(boom)
