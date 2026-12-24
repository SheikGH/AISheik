"""
Phase 10 Unit 5D — optional hardening checks (offline).

- Dependency cooldown stays OFF by default (document / opt-in only).
- No daily per-user AI quota config is introduced.
- Ollama busy saturation does not open cooldown.
"""

from __future__ import annotations

import asyncio

from app import config
from app.observability.cooldown import is_cooled_down, reset_cooldowns_for_tests
from app.observability.deadline import bind_chat_deadline, reset_chat_deadline
from app.observability.ollama_concurrency import (
    get_ollama_chat_semaphore,
    ollama_chat_slot,
    reset_ollama_chat_semaphore_for_tests,
)
from app.services.exceptions import OllamaBusyError


def test_dependency_cooldown_stays_off_by_default():
    assert config.DEPENDENCY_COOLDOWN_ENABLED is False
    assert config.DEPENDENCY_COOLDOWN_SECONDS == 30.0
    assert config.DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD == 3


def test_no_daily_ai_quota_config_exists():
    assert not hasattr(config, "AI_DAILY_QUOTA")
    assert not hasattr(config, "AI_USER_DAILY_QUOTA")
    assert not hasattr(config, "CHAT_DAILY_QUOTA")


async def test_ollama_busy_does_not_open_cooldown(monkeypatch):
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_ENABLED", True)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD", 1)
    monkeypatch.setattr("app.config.DEPENDENCY_COOLDOWN_SECONDS", 30.0)
    monkeypatch.setattr("app.config.OLLAMA_MAX_INFLIGHT", 1)
    reset_cooldowns_for_tests()
    reset_ollama_chat_semaphore_for_tests()

    sem = get_ollama_chat_semaphore()
    await sem.acquire()
    token = bind_chat_deadline(0.01)
    try:
        await asyncio.sleep(0.02)
        try:
            async with ollama_chat_slot():
                pass
            raise AssertionError("expected OllamaBusyError")
        except OllamaBusyError:
            pass
        assert is_cooled_down("ollama") is False
    finally:
        reset_chat_deadline(token)
        sem.release()
        reset_cooldowns_for_tests()
        reset_ollama_chat_semaphore_for_tests()
