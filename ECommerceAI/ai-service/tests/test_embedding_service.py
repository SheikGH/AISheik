"""
Tests for app/services/embedding_service.py (RAG Phase B)

No real embedding model is needed:
  - success tests replace the Ollama embedding call with a fake one
  - the "Ollama is down" test points at a port where nothing is listening
"""

import httpx
import pytest
from langchain_ollama import OllamaEmbeddings
from ollama import ResponseError

from app import config
from app.services.embedding_service import (
    check_embedding_model,
    create_embedding_model,
    embed_question,
    to_ollama_error,
)
from app.services.exceptions import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
)


# Cell 1: the embedding model is configured separately from the chat model


def test_embedding_model_is_nomic_embed_text_not_the_chat_model():
    # Step 1: nothing to fake; build the model object from config
    # Step 2: build it
    model = create_embedding_model()

    # Step 3: the embedding model name comes from config and is not the chat model
    assert model.model == config.EMBEDDING_MODEL
    assert model.model != config.OLLAMA_MODEL


# Cell 2: embedding a question


async def test_question_is_embedded_with_the_embedding_model(monkeypatch):
    # Step 1: fake Ollama reply. Record which model and text were sent.
    seen = []

    async def fake_aembed_query(self, text):
        seen.append((self.model, text))
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(OllamaEmbeddings, "aembed_query", fake_aembed_query)

    # Step 2: embed one question
    vector = await embed_question("Do you ship on Sundays?")

    # Step 3: the vector comes back, and the embedding model received the question
    # Example output: [0.1, 0.2, 0.3]
    assert vector == [0.1, 0.2, 0.3]
    assert seen == [(config.EMBEDDING_MODEL, "Do you ship on Sundays?")]


async def test_embedding_check_reports_ready_when_model_answers(monkeypatch):
    # Step 1: fake Ollama reply with a vector
    async def fake_aembed_query(self, text):
        return [0.5, 0.5]

    monkeypatch.setattr(OllamaEmbeddings, "aembed_query", fake_aembed_query)

    # Step 2: run the health check
    status = await check_embedding_model()

    # Step 3: the model is ready
    assert status == "ready"


# Cell 3: embedding failures


async def test_ollama_down_is_a_connection_error(monkeypatch):
    # Step 1: point at a port where nothing listens, so the real client cannot connect
    monkeypatch.setattr("app.services.embedding_service.config.OLLAMA_BASE_URL", "http://127.0.0.1:1")

    # Step 2: try to embed
    # Step 3: the failure is our connection error, not a raw library error
    with pytest.raises(OllamaConnectionError):
        await embed_question("hello")


async def test_ollama_down_makes_health_report_unavailable(monkeypatch):
    # Step 1: nothing listens on this port
    monkeypatch.setattr("app.services.embedding_service.config.OLLAMA_BASE_URL", "http://127.0.0.1:1")

    # Step 2: health check
    status = await check_embedding_model()

    # Step 3: unavailable, not a crash
    assert status == "unavailable"


async def test_missing_embedding_model_is_reported_clearly(monkeypatch):
    # Step 1: fake Ollama says the model is not installed (HTTP 404)
    async def fake_aembed_query(self, text):
        raise ResponseError("model 'nomic-embed-text' not found", 404)

    monkeypatch.setattr(OllamaEmbeddings, "aembed_query", fake_aembed_query)

    # Step 2: embed, then run the health check
    # Step 3: a clear "model missing" error, not a generic one
    with pytest.raises(OllamaModelNotFoundError):
        await embed_question("hello")
    assert await check_embedding_model() == "model_missing"


async def test_slow_ollama_is_a_timeout_error(monkeypatch):
    # Step 1: fake Ollama that never answers in time
    async def fake_aembed_query(self, text):
        raise httpx.ReadTimeout("took too long")

    monkeypatch.setattr(OllamaEmbeddings, "aembed_query", fake_aembed_query)

    # Step 2: embed
    # Step 3: a timeout error (it is also a connection error, but the more specific one)
    with pytest.raises(OllamaTimeoutError):
        await embed_question("hello")


def test_unknown_error_becomes_generic_service_error():
    # Step 1: an error nobody expected
    error = ValueError("something odd")

    # Step 2: map it
    mapped = to_ollama_error(error)

    # Step 3: a generic service error with no internal details
    assert type(mapped) is OllamaServiceError
    assert "something odd" not in str(mapped)
