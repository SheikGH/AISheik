"""
GET /api/ai/health model readiness.

These tests mock Ollama's GET /api/tags response. They do not call a live Ollama.
"""

import httpx

from app import config
from app.services.ollama_service import assess_model_readiness, configured_model_is_installed


def _tags(names: list[str]) -> httpx.Response:
    return httpx.Response(200, json={"models": [{"name": name} for name in names]})


def _installed_all() -> list[str]:
    return [config.OLLAMA_MODEL, config.LANGGRAPH_ROUTER_MODEL, config.EMBEDDING_MODEL]


def test_health_ok_when_all_required_models_are_installed(client, fake_ollama):
    fake_ollama(lambda request: _tags(_installed_all()))

    response = client.get("/api/ai/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["ollama_status"] == "connected"
    assert body["model"] == config.OLLAMA_MODEL
    assert body["model_readiness"]["chat"]["status"] == "ready"
    assert body["model_readiness"]["router"]["status"] == "ready"
    assert body["model_readiness"]["embedding"]["status"] == "ready"


def test_health_keeps_original_fields_when_readiness_is_added(client, fake_ollama):
    fake_ollama(lambda request: _tags(_installed_all()))

    body = client.get("/api/ai/health").json()

    assert body["status"] == "ok"
    assert body["ollama_status"] == "connected"
    assert body["model"] == config.OLLAMA_MODEL
    assert set(body["model_readiness"]) == {"chat", "router", "embedding"}


def test_health_degraded_when_chat_model_is_missing(client, fake_ollama):
    fake_ollama(lambda request: _tags([config.LANGGRAPH_ROUTER_MODEL, config.EMBEDDING_MODEL]))

    body = client.get("/api/ai/health").json()

    assert body["status"] == "degraded"
    assert body["ollama_status"] == "connected"
    assert body["model"] == config.OLLAMA_MODEL
    assert body["model_readiness"]["chat"]["status"] == "missing"
    assert body["model_readiness"]["router"]["status"] == "ready"
    assert body["model_readiness"]["embedding"]["status"] == "ready"


def test_health_stays_ok_when_router_model_is_missing(client, fake_ollama):
    fake_ollama(lambda request: _tags([config.OLLAMA_MODEL, config.EMBEDDING_MODEL]))

    body = client.get("/api/ai/health").json()

    assert body["status"] == "ok"
    assert body["ollama_status"] == "connected"
    assert body["model_readiness"]["chat"]["status"] == "ready"
    assert body["model_readiness"]["router"] == {
        "configured_model": config.LANGGRAPH_ROUTER_MODEL,
        "status": "missing",
    }
    assert body["model_readiness"]["embedding"]["status"] == "ready"


def test_health_stays_ok_when_embedding_model_is_missing(client, fake_ollama):
    fake_ollama(lambda request: _tags([config.OLLAMA_MODEL, config.LANGGRAPH_ROUTER_MODEL]))

    body = client.get("/api/ai/health").json()

    assert body["status"] == "ok"
    assert body["ollama_status"] == "connected"
    assert body["model_readiness"]["embedding"] == {
        "configured_model": config.EMBEDDING_MODEL,
        "status": "missing",
    }
    assert body["model_readiness"]["chat"]["status"] == "ready"
    assert body["model_readiness"]["router"]["status"] == "ready"


def test_health_degraded_when_ollama_is_unavailable(client, fake_ollama):
    def refused(request):
        raise httpx.ConnectError("refused")

    fake_ollama(refused)

    body = client.get("/api/ai/health").json()

    assert body["status"] == "degraded"
    assert body["ollama_status"] == "unavailable"
    assert body["model"] == config.OLLAMA_MODEL
    assert body["model_readiness"]["chat"]["status"] == "unavailable"
    assert body["model_readiness"]["router"]["status"] == "unavailable"
    assert body["model_readiness"]["embedding"]["status"] == "unavailable"


def test_health_reads_tags_and_does_not_generate_text(client, fake_ollama):
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        return _tags(_installed_all())

    fake_ollama(handler)
    client.get("/api/ai/health")

    assert seen == [("GET", "/api/tags")]


def test_untagged_name_matches_latest_tag_only():
    assert configured_model_is_installed("nomic-embed-text", ["nomic-embed-text:latest"]) is True
    assert configured_model_is_installed("nomic-embed-text", ["nomic-embed-text"]) is True
    assert configured_model_is_installed("nomic-embed-text", ["nomic-embed-text:v1.5"]) is False
    assert configured_model_is_installed("nomic-embed-text", ["nomic-embed-text-v2"]) is False


def test_explicit_tag_matches_that_tag_only():
    assert configured_model_is_installed("llama3.2:3b", ["llama3.2:3b"]) is True
    assert configured_model_is_installed("llama3.2:3b", ["llama3.2:1b"]) is False
    assert configured_model_is_installed("llama3.2:3b", ["llama3.2:3b-instruct"]) is False
    assert configured_model_is_installed("llama3.2:3b", ["other-llama3.2:3b"]) is False


def test_readiness_uses_configured_names(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_MODEL", "chat-model:v1")
    monkeypatch.setattr(config, "LANGGRAPH_ROUTER_MODEL", "router-model")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "embed-model")

    report = assess_model_readiness(["chat-model:v1", "router-model:latest", "embed-model:latest"])

    assert report["status"] == "ok"
    assert report["model"] == "chat-model:v1"
    assert report["model_readiness"]["chat"]["configured_model"] == "chat-model:v1"
    assert report["model_readiness"]["router"]["status"] == "ready"
    assert report["model_readiness"]["embedding"]["status"] == "ready"
