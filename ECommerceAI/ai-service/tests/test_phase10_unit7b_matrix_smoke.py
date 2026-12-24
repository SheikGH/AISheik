"""
Phase 10 Unit 7B — thin offline matrix smoke.

Asserts key production-like contracts stay wired. No Ollama/Chroma/network.
Does not claim production readiness.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.services.exceptions import (
    ChatDeadlineExceeded,
    OllamaBusyError,
    OllamaConnectionError,
    OllamaTimeoutError,
    classify_ai_error,
)
from tests.auth_helpers import auth_header_user
from tests.conftest import HeaderClient


def test_agent_execution_flags_stay_off():
    assert config.AGENT_TOOL_EXECUTION_ENABLED is False
    assert config.AGENT_HITL_ENABLED is False
    assert config.AGENT_LIVE_WRITES_ENABLED is False


def test_resource_limit_defaults_still_match_matrix():
    assert config.OLLAMA_MAX_INFLIGHT == 2
    assert config.MCP_MAX_INFLIGHT == 2
    assert config.OLLAMA_NUM_PREDICT == 1024
    assert config.CHAT_DEADLINE_SECONDS == 90.0
    assert config.CHAT_DEADLINE_SECONDS < 120.0


def test_error_categories_for_matrix_failures():
    assert classify_ai_error(ChatDeadlineExceeded("x")) == "request_deadline"
    assert classify_ai_error(OllamaBusyError("busy")) == "model_unavailable"
    assert classify_ai_error(OllamaTimeoutError("slow")) == "model_timeout"
    assert classify_ai_error(OllamaConnectionError("down")) == "model_unavailable"


def test_chat_busy_and_deadline_http_sentences(monkeypatch):
    client = HeaderClient(TestClient(app), auth_header_user())

    async def raise_busy(*_args, **_kwargs):
        raise OllamaBusyError("The AI model is busy. Please try again in a moment.")

    monkeypatch.setattr("app.api.routes.run_chat", raise_busy)
    busy = client.post("/api/ai/chat", json={"message": "hello", "conversation_id": "u7b-busy"})
    assert busy.status_code == 503
    assert busy.json()["detail"] == "The AI model is busy. Please try again in a moment."

    async def raise_deadline(*_args, **_kwargs):
        raise ChatDeadlineExceeded("Chat deadline exceeded.")

    monkeypatch.setattr("app.api.routes.run_chat", raise_deadline)
    deadline = client.post(
        "/api/ai/chat",
        json={"message": "hello", "conversation_id": "u7b-deadline"},
    )
    assert deadline.status_code == 504
    assert deadline.json()["detail"] == (
        "The chat request timed out before a complete answer was ready."
    )


def test_chat_ollama_down_sentence(monkeypatch):
    client = HeaderClient(TestClient(app), auth_header_user())

    async def raise_down(*_args, **_kwargs):
        raise OllamaConnectionError("Could not reach Ollama")

    monkeypatch.setattr("app.api.routes.run_chat", raise_down)
    response = client.post(
        "/api/ai/chat",
        json={"message": "hello", "conversation_id": "u7b-down"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama is unavailable. Ensure it is running locally."
