"""
Ollama helper functions.

Ollama is the local LLM program running on your PC (port 11434).
We talk to it with plain HTTP requests, like a browser does.

Ollama APIs used here:
  GET  /api/tags  -> is Ollama running? which models are installed?
  POST /api/chat  -> ask a question and get an answer
"""

# Cell 1: imports and logger
import logging

import httpx

from app import config
from app.models.schemas import OllamaModelInfo
from app.services.exceptions import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
)

logger = logging.getLogger(__name__)


# Cell 2: send one request to Ollama and return the JSON data
async def _send_request(method: str, path: str, payload: dict | None = None) -> dict:
    # Step 1: build the full address, for example http://localhost:11434/api/tags
    url = config.OLLAMA_BASE_URL + path

    # Step 2: send the request and wait for Ollama to reply
    try:
        async with httpx.AsyncClient(timeout=config.OLLAMA_TIMEOUT_SECONDS) as client:
            response = await client.request(method, url, json=payload)
    except httpx.TimeoutException as error:
        raise OllamaConnectionError("Ollama request timed out") from error
    except httpx.HTTPError as error:
        raise OllamaConnectionError("Could not reach Ollama") from error

    # Step 3: a 404 usually means the model is not installed
    if response.status_code == 404:
        raise OllamaModelNotFoundError(f"Model '{config.OLLAMA_MODEL}' not found")

    # Step 4: any other error code is a general Ollama problem
    if response.status_code >= 400:
        logger.error("Ollama returned HTTP %s", response.status_code)
        raise OllamaServiceError(f"Ollama HTTP {response.status_code}")

    # Step 5: read the JSON answer
    try:
        data = response.json()
    except ValueError as error:
        raise OllamaServiceError("Ollama returned invalid JSON") from error

    # Step 6: some errors come back as {"error": "..."} with status 200
    if "error" in data:
        if "not found" in str(data["error"]).lower():
            raise OllamaModelNotFoundError(f"Model '{config.OLLAMA_MODEL}' not found")
        raise OllamaServiceError("Ollama returned an error")

    return data


# Cell 3: read installed model names from GET /api/tags (no text generation)
# None means Ollama did not return a usable list. An empty list means it is up with no models.
async def read_installed_model_names() -> list[str] | None:
    # Step 1: ask Ollama for its model list (a cheap "are you there?" call)
    try:
        async with httpx.AsyncClient(timeout=config.OLLAMA_TIMEOUT_SECONDS) as client:
            response = await client.get(config.OLLAMA_BASE_URL + "/api/tags")
    except httpx.HTTPError:
        logger.warning("Ollama is not reachable")
        return None

    # Step 2: anything other than 200 means the list cannot be trusted
    if response.status_code != 200:
        logger.warning("Ollama /api/tags returned HTTP %s", response.status_code)
        return None

    # Step 3: copy installed names. This call does not load or run a model.
    try:
        data = response.json()
    except ValueError:
        logger.warning("Ollama /api/tags returned invalid JSON")
        return None

    names: list[str] = []
    for item in data.get("models") or []:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


# Cell 3b: is Ollama running? (True / False)
async def check_ollama() -> bool:
    return await read_installed_model_names() is not None


def configured_model_is_installed(configured_name: str, installed_names: list[str]) -> bool:
    # Step 1: compare the resolved config name with the names Ollama reported
    configured = (configured_name or "").strip()
    if not configured:
        return False
    installed = {(name or "").strip() for name in installed_names}
    installed.discard("")

    # Step 2: an explicit tag must match that tag exactly (llama3.2:3b != llama3.2:1b)
    if configured in installed:
        return True

    # Step 3: a name with no tag also matches Ollama's default :latest tag
    #   nomic-embed-text matches nomic-embed-text:latest, not nomic-embed-text:v1.5
    if ":" not in configured and f"{configured}:latest" in installed:
        return True
    return False


def assess_model_readiness(installed_names: list[str] | None) -> dict:
    # Step 1: roles come from the resolved settings, not from hardcoded substitutes
    configured_roles = {
        "chat": config.OLLAMA_MODEL,
        "router": config.LANGGRAPH_ROUTER_MODEL,
        "embedding": config.EMBEDDING_MODEL,
    }
    connected = installed_names is not None
    names = installed_names or []
    model_readiness = {}
    for role, configured in configured_roles.items():
        if not connected:
            role_status = "unavailable"
        elif configured_model_is_installed(configured, names):
            role_status = "ready"
        else:
            role_status = "missing"
        model_readiness[role] = {
            "configured_model": configured,
            "status": role_status,
        }

    # Step 2: only a down Ollama service or a missing chat model degrades health
    if not connected or model_readiness["chat"]["status"] != "ready":
        overall = "degraded"
    else:
        overall = "ok"

    return {
        "status": overall,
        "ollama_status": "connected" if connected else "unavailable",
        "model": config.OLLAMA_MODEL,
        "model_readiness": model_readiness,
    }


# Cell 4: list the models installed in Ollama
async def get_installed_models() -> list[OllamaModelInfo]:
    # Step 1: ask Ollama for the list
    data = await _send_request("GET", "/api/tags")

    # Step 2: copy the useful fields into a simple list
    models = []
    for item in data.get("models", []):
        if item.get("name"):
            models.append(
                OllamaModelInfo(
                    name=item["name"],
                    size=item.get("size"),
                    modified_at=item.get("modified_at"),
                )
            )

    # Step 3: return the list
    return models


# Cell 5: ask the model a question
# Example output: "Hi! How can I help?"
async def ask_ollama(messages: list[dict]) -> str:
    # Step 1: build the request body
    #   messages example: [{"role": "user", "content": "Hello"}]
    payload = {
        "model": config.OLLAMA_MODEL,
        "messages": messages,
        "stream": False,  # False = wait for the full answer at once
        "options": {"temperature": config.OLLAMA_TEMPERATURE},
    }

    # Step 2: send it to Ollama
    data = await _send_request("POST", "/api/chat", payload)

    # Step 3: take the text out of the answer
    answer = (data.get("message") or {}).get("content", "")

    # Step 4: an empty answer is treated as an error
    if not answer:
        raise OllamaServiceError("Empty response from Ollama")

    return answer
