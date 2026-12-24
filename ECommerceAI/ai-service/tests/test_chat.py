"""
POST /api/ai/chat

Cases:
  - happy path with history (and exact response fields)
  - conversation id is created when missing
  - invalid body (empty, missing, spaces-only) -> 422
  - Ollama down         -> 503 (fake service, and real pipeline with fake model)
  - model not installed -> 404 (fake service, and real pipeline with fake model)
  - timeout             -> 503 with a timeout message
  - unexpected errors   -> 502 / 500, never a stack trace
"""

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from ollama import ResponseError

from app.main import app
from app.services.exceptions import classify_ai_error
from app.services.exceptions import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
)


def test_chat_success_with_history(client, monkeypatch):
    # Step 1: fake Ollama reply
    fake_ask = AsyncMock(return_value="Hello from the mock model.")
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    # Step 2: send a question with history
    response = client.post(
        "/api/ai/chat",
        json={
            "message": "Hi",
            "conversation_id": "conv-123",
            "conversation_history": [
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ],
        },
    )

    # Step 3: check the HTTP answer
    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == "conv-123"
    assert body["user_message"] == "Hi"
    assert body["assistant_message"] == "Hello from the mock model."
    assert body["model"] == "llama3.2:3b"

    # Step 4: check the history and question that were sent to LangChain
    #   Client-seeded assistant history is wrapped as untrusted data (Phase 2).
    #   ask_langchain(history, question) -> history is args[0], question is args[1]
    sent_history = fake_ask.call_args.args[0]
    sent_question = fake_ask.call_args.args[1]
    assert sent_history[0].content == "Earlier question"
    assert "<untrusted_prior_assistant>" in sent_history[1].content
    assert "Earlier answer" in sent_history[1].content
    assert sent_question == "Hi"


def test_chat_creates_conversation_id_when_missing(client, monkeypatch):
    # Step 1: fake Ollama reply
    monkeypatch.setattr("app.services.chat_service.ask_langchain", AsyncMock(return_value="OK"))

    # Step 2: send without conversation_id
    response = client.post("/api/ai/chat", json={"message": "Ping"})

    # Step 3: a new id should be returned
    assert response.status_code == 200
    assert response.json()["conversation_id"]


def test_chat_empty_message_is_rejected(client):
    # Step 1: an empty message (no fake needed, validation happens first)
    # Step 2: send it
    response = client.post("/api/ai/chat", json={"message": ""})

    # Step 3: rejected with 422
    assert response.status_code == 422


def test_chat_missing_message_is_rejected(client):
    # Step 1: a body with no message field
    # Step 2: send it
    response = client.post("/api/ai/chat", json={"conversation_id": "x"})

    # Step 3: rejected with 422
    assert response.status_code == 422


def test_chat_ollama_down_returns_503(client, monkeypatch):
    # Step 1: fake Ollama being offline
    fake_ask = AsyncMock(side_effect=OllamaConnectionError("down"))
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    # Step 2: send a question
    response = client.post("/api/ai/chat", json={"message": "Hi"})

    # Step 3: expect 503
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()


def test_chat_model_missing_returns_404(client, monkeypatch):
    # Step 1: fake "model not installed"
    fake_ask = AsyncMock(side_effect=OllamaModelNotFoundError("missing"))
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    # Step 2: send a question
    response = client.post("/api/ai/chat", json={"message": "Hi"})

    # Step 3: expect 404
    assert response.status_code == 404
    assert "model" in response.json()["detail"].lower()


# Cell 2: API compatibility (Angular depends on these exact field names)


def test_chat_response_has_exact_original_fields(client, monkeypatch):
    # Step 1: fake reply; keep tracing off so run id stays null in this contract test
    monkeypatch.setattr("app.services.chat_service.ask_langchain", AsyncMock(return_value="OK"))
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)

    # Step 2: send a question with a conversation id
    response = client.post("/api/ai/chat", json={"message": "Hi", "conversation_id": "c-1"})

    # Step 3: original chat fields remain, plus Step 4 source fields
    body = response.json()
    assert set(body.keys()) == {
        "conversation_id",
        "user_message",
        "assistant_message",
        "model",
        "response_time",
        "sources",
        "found",
        "langsmith_run_id",
        "metrics",
        "awaiting_approval",
        "approval_id",
        "approval_summary",
        "approval_expires_at",
        "approval_action_type",
        "approval_order_id",
    }
    assert isinstance(body["response_time"], float)
    assert body["sources"] == []
    assert body["found"] is None
    assert body["langsmith_run_id"] is None
    assert isinstance(body["metrics"], dict)
    assert "stages_ms" in body["metrics"]
    assert "tokens" in body["metrics"]


# Cell 3: the real pipeline (only the fake model is replaced) returns the same status codes


def test_chat_connection_refused_through_real_pipeline_returns_503(client, monkeypatch):
    # Step 1: fake model whose call fails like a refused connection
    fake_chain = MagicMock()
    fake_chain.ainvoke = AsyncMock(side_effect=ConnectionError("refused"))
    monkeypatch.setattr("app.services.langchain_service.build_chat_chain", lambda: fake_chain)

    # Step 2: send a question (ask_langchain runs for real)
    response = client.post("/api/ai/chat", json={"message": "Hi"})

    # Step 3: 503 with the connection message
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()


def test_chat_model_missing_through_real_pipeline_returns_404(client, monkeypatch):
    # Step 1: fake model that says "model not found" (HTTP 404 from Ollama)
    fake_chain = MagicMock()
    fake_chain.ainvoke = AsyncMock(side_effect=ResponseError("model 'x' not found", 404))
    monkeypatch.setattr("app.services.langchain_service.build_chat_chain", lambda: fake_chain)

    # Step 2: send a question (ask_langchain runs for real)
    response = client.post("/api/ai/chat", json={"message": "Hi"})

    # Step 3: 404 with the model message
    assert response.status_code == 404
    assert "model" in response.json()["detail"].lower()


# Cell 4: error handling and input validation (Step 8)


def test_chat_timeout_returns_503_with_timeout_message(client, monkeypatch):
    # Step 1: fake Ollama taking too long
    fake_ask = AsyncMock(side_effect=OllamaTimeoutError("slow"))
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    # Step 2: send a question
    response = client.post("/api/ai/chat", json={"message": "Hi"})

    # Step 3: still 503 (same as before), but the message says it was a timeout
    assert response.status_code == 503
    assert "too long" in response.json()["detail"].lower()


def test_chat_unexpected_model_error_returns_502_without_internal_details(client, monkeypatch):
    # Step 1: fake a model error that contains internal text
    fake_ask = AsyncMock(side_effect=OllamaServiceError("secret internal text"))
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    # Step 2: send a question
    response = client.post("/api/ai/chat", json={"message": "Hi"})

    # Step 3: 502 with a fixed message; the internal text never reaches the client
    assert response.status_code == 502
    assert response.json()["detail"] == "Failed to get a response from the language model."
    assert "secret" not in response.text


def test_chat_crash_returns_500_without_stack_trace(monkeypatch):
    # Step 1: fake a crash that is not one of our known errors
    from tests.auth_helpers import auth_header_user, configure_internal_jwt

    fake_ask = AsyncMock(side_effect=RuntimeError("boom: secret stack detail"))
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)
    configure_internal_jwt(monkeypatch)

    # Step 2: send a question (raise_server_exceptions=False = behave like a real server)
    with TestClient(app, raise_server_exceptions=False) as safe_client:
        response = safe_client.post(
            "/api/ai/chat",
            json={"message": "Hi"},
            headers=auth_header_user(),
        )

    # Step 3: generic 500, no traceback or internal text
    assert response.status_code == 500
    assert response.json()["detail"] == "An unexpected error occurred."
    assert "Traceback" not in response.text
    assert "secret" not in response.text


@pytest.mark.parametrize(
    ("error", "status_code", "detail", "log_fragment"),
    [
        (
            OllamaModelNotFoundError("missing"),
            404,
            "Configured model is not available in Ollama.",
            "Model not found",
        ),
        (
            OllamaTimeoutError("slow"),
            503,
            "Ollama took too long to answer. Please try again in a moment.",
            "Ollama timed out during chat",
        ),
        (
            OllamaConnectionError("down"),
            503,
            "Ollama is unavailable. Ensure it is running locally.",
            "Ollama unavailable during chat",
        ),
        (
            OllamaServiceError("secret internal text"),
            502,
            "Failed to get a response from the language model.",
            "Ollama chat failed",
        ),
    ],
)
def test_ollama_chat_failure_logs_include_correlation_id(
    client, monkeypatch, caplog, error, status_code, detail, log_fragment
):
    question = "Hello there friend"
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)
    monkeypatch.setattr(
        "app.services.chat_service.ask_langchain",
        AsyncMock(side_effect=error),
    )

    with caplog.at_level(logging.ERROR, logger="app.api.routes"):
        response = client.post(
            "/api/ai/chat",
            json={"message": question},
            headers={"X-Correlation-Id": "corr-ollama-1"},
        )

    assert response.status_code == status_code
    assert response.json()["detail"] == detail
    assert question not in response.text
    matching = [record.message for record in caplog.records if log_fragment in record.message]
    assert matching
    assert "correlation=corr-ollama-1" in matching[-1]
    assert f"category={classify_ai_error(error)}" in matching[-1]
    assert "route=general" in matching[-1]
    assert question not in matching[-1]
    assert "secret internal text" not in matching[-1]


def test_ollama_model_list_failure_log_includes_correlation_id(client, monkeypatch, caplog):
    monkeypatch.setattr(
        "app.api.routes.get_installed_models",
        AsyncMock(side_effect=OllamaConnectionError("down")),
    )

    with caplog.at_level(logging.ERROR, logger="app.api.routes"):
        response = client.get(
            "/api/ai/models",
            headers={"X-Correlation-Id": "corr-models-1"},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama is unavailable. Ensure it is running locally."
    matching = [
        record.message
        for record in caplog.records
        if "Ollama unavailable while listing models" in record.message
    ]
    assert matching
    assert "correlation=corr-models-1" in matching[-1]


def test_chat_whitespace_only_message_is_rejected(client):
    # Step 1: a message with only spaces and newlines
    # Step 2: send it
    response = client.post("/api/ai/chat", json={"message": "   \n\t  "})

    # Step 3: rejected with 422 before reaching the model
    assert response.status_code == 422


def test_chat_message_with_extra_spaces_is_accepted(client, monkeypatch):
    # Step 1: fake reply
    monkeypatch.setattr("app.services.chat_service.ask_langchain", AsyncMock(return_value="OK"))

    # Step 2: send a real message padded with spaces
    response = client.post("/api/ai/chat", json={"message": "  Hi there  "})

    # Step 3: accepted (200)
    assert response.status_code == 200
