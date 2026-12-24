"""
Phase 10 Unit 6C — chat-turn execution audit.

Offline only: no Ollama, Chroma, or network.
"""

from __future__ import annotations

import logging

from app.auth.internal_jwt import AuthenticatedPrincipal
from app.auth.request_context import (
    bind_request_auth,
    bind_request_conversation_id,
    reset_request_auth,
    reset_request_conversation_id,
)
from app.observability.ai_metrics import bind_ai_metrics, reset_ai_metrics, set_metrics_route
from app.security.chat_audit import (
    CHAT_OUTCOMES,
    log_chat_execution,
    log_chat_execution_from_metrics,
    outcome_from_exception,
)
from app.services.exceptions import (
    ChatDeadlineExceeded,
    ClientDisconnectedError,
    OllamaBusyError,
    classify_ai_error,
)


USER = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


def test_chat_outcomes_include_success_and_awaiting():
    assert "success" in CHAT_OUTCOMES
    assert "awaiting_approval" in CHAT_OUTCOMES
    assert "busy" in CHAT_OUTCOMES


def test_outcome_from_exception_mapping():
    assert outcome_from_exception(ChatDeadlineExceeded("x")) == "timeout"
    assert outcome_from_exception(ClientDisconnectedError("x")) == "cancelled"
    assert outcome_from_exception(OllamaBusyError("x")) == "busy"
    assert outcome_from_exception(ValueError("bad")) == "blocked"
    assert outcome_from_exception(RuntimeError("x")) == "error"


def test_log_chat_execution_includes_ids_not_message_body(caplog):
    principal = AuthenticatedPrincipal(
        subject=USER,
        user_id=USER,
        email="secret@example.com",
        roles=("User",),
        correlation_id="corr-6c",
        is_service=False,
    )
    tokens = bind_request_auth("Bearer super-secret-jwt", principal)
    conv = bind_request_conversation_id("conv-6c")
    metrics = bind_ai_metrics("corr-6c")
    try:
        set_metrics_route("general")
        with caplog.at_level(logging.INFO):
            log_chat_execution(
                kind="chat",
                outcome="success",
                ok=True,
                route="general",
                prompt_version="general_v1",
                duration_ms=123.4,
                model_calls=2,
                has_langsmith_run=False,
                models={"chat_model": "llama3.2:3b", "router_model": "qwen2.5:7b"},
            )
    finally:
        reset_ai_metrics(metrics)
        reset_request_conversation_id(conv)
        reset_request_auth(tokens)

    joined = " ".join(record.getMessage() for record in caplog.records)
    assert "event=chat_execution" in joined
    assert "kind=chat" in joined
    assert "outcome=success" in joined
    assert "route=general" in joined
    assert "prompt_version=general_v1" in joined
    assert f"user_id={USER}" in joined
    assert "correlation_id=corr-6c" in joined
    assert "conversation_id=conv-6c" in joined
    assert "chat_model=llama3.2:3b" in joined
    assert "super-secret-jwt" not in joined
    assert "secret@example.com" not in joined
    assert "Please cancel my order" not in joined
    assert "You are a helpful" not in joined


def test_log_chat_failure_uses_warning_and_category(caplog):
    with caplog.at_level(logging.WARNING):
        log_chat_execution_from_metrics(
            kind="chat",
            outcome="timeout",
            ok=False,
            route="rag",
            duration_ms=90000.0,
            error=ChatDeadlineExceeded("deadline"),
            metrics_snapshot={"prompt_version": "rag_v1", "model_calls": 1, "models": {}},
        )
    joined = " ".join(record.getMessage() for record in caplog.records)
    assert "event=chat_execution" in joined
    assert "outcome=timeout" in joined
    assert f"category={classify_ai_error(ChatDeadlineExceeded('deadline'))}" in joined
    assert any(record.levelno >= logging.WARNING for record in caplog.records)


def test_log_chat_execution_swallows_logger_failures(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("logger broken")

    monkeypatch.setattr("app.security.chat_audit.logger.info", boom)
    monkeypatch.setattr("app.security.chat_audit.logger.warning", boom)
    log_chat_execution(kind="chat", outcome="success", ok=True, route="general")


def test_approval_audit_line(caplog):
    with caplog.at_level(logging.INFO):
        log_chat_execution(
            kind="approval",
            outcome="success",
            ok=True,
            route="agent",
            approval_decision="approved",
            duration_ms=50.0,
        )
    joined = " ".join(record.getMessage() for record in caplog.records)
    assert "kind=approval" in joined
    assert "approval_decision=approved" in joined
