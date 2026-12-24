"""
Phase 10 Unit 5B — Ollama generation budgets (num_predict / optional num_ctx).

Mocked only. Does not call Ollama or invent token counts.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.observability.ai_metrics import (
    bind_ai_metrics,
    record_usage_from_message,
    reset_ai_metrics,
    snapshot_ai_metrics,
)
from app.services.ollama_generation import ollama_generation_kwargs


def test_generation_kwargs_include_num_predict_by_default(monkeypatch):
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_PREDICT", 1024)
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_CTX", 0)
    assert ollama_generation_kwargs() == {"num_predict": 1024}


def test_generation_kwargs_include_optional_num_ctx(monkeypatch):
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_PREDICT", 512)
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_CTX", 4096)
    assert ollama_generation_kwargs() == {"num_predict": 512, "num_ctx": 4096}


def test_generation_kwargs_omit_budgets_when_disabled(monkeypatch):
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_PREDICT", 0)
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_CTX", 0)
    assert ollama_generation_kwargs() == {}


def test_create_chat_model_receives_num_predict(monkeypatch):
    captured: dict = {}

    def fake_chat_ollama(**kwargs):
        captured.update(kwargs)
        return MagicMock(name="ChatOllama")

    monkeypatch.setattr("app.services.langchain_service.ChatOllama", fake_chat_ollama)
    monkeypatch.setattr("app.services.langchain_service.config.OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_PREDICT", 1024)
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_CTX", 0)

    from app.services.langchain_service import create_chat_model

    create_chat_model()
    assert captured["model"] == "llama3.2:3b"
    assert captured["num_predict"] == 1024
    assert "num_ctx" not in captured


def test_create_rag_model_receives_num_predict(monkeypatch):
    captured: dict = {}

    def fake_chat_ollama(**kwargs):
        captured.update(kwargs)
        return MagicMock(name="ChatOllama")

    monkeypatch.setattr("app.services.rag_chain.ChatOllama", fake_chat_ollama)
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_PREDICT", 1024)
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_CTX", 0)

    from app.services.rag_chain import create_rag_model

    create_rag_model()
    assert captured["num_predict"] == 1024


def test_create_mcp_chat_model_receives_num_predict(monkeypatch):
    captured: dict = {}

    def fake_chat_ollama(**kwargs):
        captured.update(kwargs)
        return MagicMock(name="ChatOllama")

    monkeypatch.setattr("app.services.mcp_chat_service.ChatOllama", fake_chat_ollama)
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_PREDICT", 1024)
    monkeypatch.setattr("app.services.ollama_generation.config.OLLAMA_NUM_CTX", 0)

    from app.services.mcp_chat_service import create_mcp_chat_model

    create_mcp_chat_model()
    assert captured["num_predict"] == 1024


def test_missing_usage_metadata_still_stays_null_with_budgets_enabled():
    token = bind_ai_metrics("corr-5b-tokens")
    try:
        record_usage_from_message(
            SimpleNamespace(id="no-usage", usage_metadata=None),
            role="chat",
            model_name="llama3.2:3b",
        )
        snap = snapshot_ai_metrics()
        assert snap["tokens"]["prompt"] is None
        assert snap["tokens"]["completion"] is None
        assert snap["tokens"]["total"] is None
        assert snap["tokens_complete"] is False
        assert 256 not in snap["tokens"].values()
        assert 1024 not in snap["tokens"].values()
    finally:
        reset_ai_metrics(token)
