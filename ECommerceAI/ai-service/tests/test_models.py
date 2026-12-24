"""
GET /api/ai/models

Cases:
  - list models OK
  - Ollama down -> 503
"""

from unittest.mock import AsyncMock

from app.models.schemas import OllamaModelInfo
from app.services.exceptions import OllamaConnectionError


def test_list_models_success(client, monkeypatch):
    # Step 1: fake list of installed models
    fake_models = [
        OllamaModelInfo(name="llama3.2:3b", size=2019393189, modified_at="2026-01-01T00:00:00Z"),
        OllamaModelInfo(name="nomic-embed-text:latest", size=100),
    ]
    monkeypatch.setattr("app.api.routes.get_installed_models", AsyncMock(return_value=fake_models))

    # Step 2: call the endpoint
    response = client.get("/api/ai/models")

    # Step 3: check the answer
    assert response.status_code == 200
    body = response.json()
    assert body["configured_model"] == "llama3.2:3b"
    assert len(body["models"]) == 2
    assert body["models"][0]["name"] == "llama3.2:3b"


def test_list_models_response_has_exact_original_fields(client, monkeypatch):
    # Step 1: one fake installed model
    fake_models = [OllamaModelInfo(name="llama3.2:3b", size=1, modified_at="2026-01-01T00:00:00Z")]
    monkeypatch.setattr("app.api.routes.get_installed_models", AsyncMock(return_value=fake_models))

    # Step 2: call the endpoint
    body = client.get("/api/ai/models").json()

    # Step 3: top-level fields and per-model fields match the original contract
    assert set(body.keys()) == {"models", "configured_model"}
    assert set(body["models"][0].keys()) == {"name", "size", "modified_at"}


def test_list_models_ollama_down_returns_503(client, monkeypatch):
    # Step 1: fake Ollama being offline
    fake_list = AsyncMock(side_effect=OllamaConnectionError("down"))
    monkeypatch.setattr("app.api.routes.get_installed_models", fake_list)

    # Step 2: call the endpoint
    response = client.get("/api/ai/models")

    # Step 3: expect 503
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()
