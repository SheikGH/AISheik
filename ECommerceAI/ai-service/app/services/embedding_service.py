"""
Embedding model for the knowledge base (RAG Phase B).

An embedding turns text into a list of numbers (a vector). Texts with a similar
meaning get vectors that point in a similar direction. Search compares the
question's vector with the chunk vectors, so it can find the right FAQ even
when the customer uses different words.

This file is the only place that builds the embedding model. It uses
nomic-embed-text (EMBEDDING_MODEL), never the chat model.

What this file does:
  1) Build one OllamaEmbeddings object from config
  2) Turn Ollama problems into our own error types
  3) Embed one customer question (used by retrieval in Phase C)
  4) Check that the embedding model answers (used by health checks)

Chunks are embedded inside vector_store.py, because Chroma calls the same
embedding object when it saves them.
"""

# Cell 1: imports
import logging

import httpx
from langchain_ollama import OllamaEmbeddings
from ollama import ResponseError

from app import config
from app.services.exceptions import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
)

logger = logging.getLogger(__name__)


# Cell 2: build the embedding model from config
# Example: OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
def create_embedding_model() -> OllamaEmbeddings:
    # Step 1: the model name comes from EMBEDDING_MODEL in .env
    # Step 2: same Ollama address and timeout as the chat model
    #   why: a slow embedding should fail with a clear error, not hang forever
    return OllamaEmbeddings(
        model=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        client_kwargs={"timeout": config.OLLAMA_TIMEOUT_SECONDS},
    )


# Cell 3: turn Ollama problems into our own error types
# Why: routes and tests should not need to know about httpx or the ollama package
def to_ollama_error(error: Exception) -> OllamaServiceError:
    # Step 1: the embedding model is not installed in Ollama
    if isinstance(error, ResponseError):
        if error.status_code == 404 or "not found" in str(error).lower():
            return OllamaModelNotFoundError(
                f"Embedding model '{config.EMBEDDING_MODEL}' is not installed. Run: ollama pull {config.EMBEDDING_MODEL}"
            )
        return OllamaServiceError("Ollama returned an error for the embedding request")

    # Step 2: Ollama answered too slowly (check before connection errors, it is a more specific case)
    if isinstance(error, httpx.TimeoutException):
        return OllamaTimeoutError("Ollama embedding request timed out")

    # Step 3: Ollama is not running or cannot be reached
    if isinstance(error, (ConnectionError, httpx.ConnectError)):
        return OllamaConnectionError("Could not reach Ollama for embeddings")

    # Step 4: anything else is logged on the server; the caller gets a generic message
    logger.error("Unexpected embedding error: %s", error)
    return OllamaServiceError("Unexpected embedding error")


# Cell 4: embed one customer question
# Example output: [0.0123, -0.0456, 0.0789, ...]  (one vector, about 768 numbers)
async def embed_question(question: str) -> list[float]:
    from app.observability.ai_metrics import record_embedding_call, stage_timer

    # Step 1: build the embedding model (no network call yet)
    model = create_embedding_model()

    # Step 2: ask Ollama for the vector; map any failure to our own error types
    #   Embeddings expose latency only (no chat usage_metadata / token counts).
    timed = None
    try:
        with stage_timer("rag_embed") as timed:
            vector = await model.aembed_query(question)
    except Exception as error:
        raise to_ollama_error(error) from error

    record_embedding_call(
        model_name=config.EMBEDDING_MODEL,
        duration_ms=None if timed is None else timed.duration_ms,
    )

    # Step 3: return the vector
    return vector


# Cell 5: is the embedding model ready? (used by health checks)
# Example output: "ready", "model_missing" or "unavailable"
async def check_embedding_model() -> str:
    # Step 1: embed a short test sentence
    try:
        await embed_question("health check")
    # Step 2: a missing model is a different fix from a stopped Ollama
    except OllamaModelNotFoundError:
        return "model_missing"
    except OllamaServiceError:
        return "unavailable"

    # Step 3: the model answered
    return "ready"
