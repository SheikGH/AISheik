"""
Phase 10 Unit 5C — in-process Ollama / chat concurrency gate.

Offline only: no Ollama, Chroma, or network.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.observability.deadline import bind_chat_deadline, reset_chat_deadline
from app.observability.ollama_concurrency import (
    get_ollama_chat_semaphore,
    ollama_chat_semaphore_locked_count,
    ollama_chat_slot,
    reset_ollama_chat_semaphore_for_tests,
)
from app.services.exceptions import OllamaBusyError, classify_ai_error
from tests.auth_helpers import auth_header_user
from tests.conftest import HeaderClient


def test_ollama_max_inflight_default():
    from app import config

    assert config.OLLAMA_MAX_INFLIGHT == 2


def test_ollama_busy_error_classifies_as_model_unavailable():
    assert classify_ai_error(OllamaBusyError("busy")) == "model_unavailable"


async def test_ollama_chat_concurrency_never_exceeds_limit(monkeypatch):
    monkeypatch.setattr("app.config.OLLAMA_MAX_INFLIGHT", 2)
    reset_ollama_chat_semaphore_for_tests()

    peak = {"value": 0}
    hold = asyncio.Event()

    async def worker():
        async with ollama_chat_slot():
            peak["value"] = max(peak["value"], ollama_chat_semaphore_locked_count())
            await hold.wait()

    tasks = [asyncio.create_task(worker()) for _ in range(3)]
    await asyncio.sleep(0.05)
    assert peak["value"] <= 2
    assert ollama_chat_semaphore_locked_count() == 2
    hold.set()
    await asyncio.gather(*tasks)
    assert ollama_chat_semaphore_locked_count() == 0


async def test_ollama_chat_cancel_releases_slot(monkeypatch):
    monkeypatch.setattr("app.config.OLLAMA_MAX_INFLIGHT", 2)
    reset_ollama_chat_semaphore_for_tests()

    async def hold_slot():
        async with ollama_chat_slot():
            await asyncio.sleep(30)

    task = asyncio.create_task(hold_slot())
    await asyncio.sleep(0.05)
    assert ollama_chat_semaphore_locked_count() == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ollama_chat_semaphore_locked_count() == 0


async def test_ollama_chat_acquire_deadline_exhausted_raises_busy(monkeypatch):
    monkeypatch.setattr("app.config.OLLAMA_MAX_INFLIGHT", 1)
    reset_ollama_chat_semaphore_for_tests()
    sem = get_ollama_chat_semaphore()
    await sem.acquire()
    token = bind_chat_deadline(0.01)
    try:
        await asyncio.sleep(0.02)
        with pytest.raises(OllamaBusyError):
            async with ollama_chat_slot():
                pass
    finally:
        reset_chat_deadline(token)
        sem.release()


def test_chat_busy_returns_distinct_503(monkeypatch):
    async def raise_busy(*_args, **_kwargs):
        raise OllamaBusyError("The AI model is busy. Please try again in a moment.")

    monkeypatch.setattr("app.api.routes.run_chat", raise_busy)
    client = HeaderClient(TestClient(app), auth_header_user())
    response = client.post(
        "/api/ai/chat",
        json={"message": "hello", "conversation_id": "unit5c-busy"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "The AI model is busy. Please try again in a moment."
