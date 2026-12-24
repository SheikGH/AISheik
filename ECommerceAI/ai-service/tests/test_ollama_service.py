"""
Tests for app/services/ollama_service.py

A fake handler replaces the network, so no real Ollama is needed.
"""

import json

import httpx
import pytest

from app.services.exceptions import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
)
from app.services.ollama_service import ask_ollama, check_ollama, get_installed_models


# Cell 1: check_ollama


async def test_check_ollama_true_when_200(fake_ollama):
    # Step 1: fake Ollama answers 200
    fake_ollama(lambda request: httpx.Response(200, json={"models": []}))

    # Step 2: check
    assert await check_ollama() is True


async def test_check_ollama_false_when_connection_refused(fake_ollama):
    # Step 1: fake a refused connection
    def refused(request):
        raise httpx.ConnectError("refused")

    fake_ollama(refused)

    # Step 2: check
    assert await check_ollama() is False


# Cell 2: get_installed_models


async def test_get_installed_models_reads_names(fake_ollama):
    # Step 1: fake model list
    fake_ollama(lambda request: httpx.Response(200, json={"models": [{"name": "llama3.2:3b", "size": 10}]}))

    # Step 2: read models
    models = await get_installed_models()

    # Step 3: check the first name
    assert models[0].name == "llama3.2:3b"


# Cell 3: ask_ollama


async def test_ask_ollama_returns_answer_text(fake_ollama):
    # Step 1: fake answer and remember what we sent
    sent_bodies = []

    def handler(request):
        sent_bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Hi there"}})

    fake_ollama(handler)

    # Step 2: ask a question
    answer = await ask_ollama([{"role": "user", "content": "Hello"}])

    # Step 3: check the answer and the request we sent
    assert answer == "Hi there"
    assert sent_bodies[0]["stream"] is False
    assert sent_bodies[0]["messages"] == [{"role": "user", "content": "Hello"}]


async def test_ask_ollama_model_not_found(fake_ollama):
    # Step 1: fake "model not installed" (404)
    fake_ollama(lambda request: httpx.Response(404, text="model not found"))

    # Step 2: asking should raise "model not found"
    with pytest.raises(OllamaModelNotFoundError):
        await ask_ollama([{"role": "user", "content": "Hello"}])


async def test_ask_ollama_connection_refused(fake_ollama):
    # Step 1: fake a refused connection
    def refused(request):
        raise httpx.ConnectError("refused")

    fake_ollama(refused)

    # Step 2: asking should raise "cannot reach Ollama"
    with pytest.raises(OllamaConnectionError):
        await ask_ollama([{"role": "user", "content": "Hello"}])


async def test_ask_ollama_empty_answer_is_error(fake_ollama):
    # Step 1: fake an empty answer
    fake_ollama(lambda request: httpx.Response(200, json={"message": {"content": ""}}))

    # Step 2: asking should raise a general error
    with pytest.raises(OllamaServiceError):
        await ask_ollama([{"role": "user", "content": "Hello"}])
