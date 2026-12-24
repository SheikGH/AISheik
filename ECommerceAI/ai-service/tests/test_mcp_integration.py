"""
End-to-end integration tests for the complete chatbot (Phase G):
  FastAPI -> LangGraph workflow (app/graph/workflow.py) -> LangChain + MCP Client -> mcp-server -> ASP.NET Core API -> SQL Server
  AND
  FastAPI -> LangGraph workflow / knowledge_routes -> ChromaDB RAG -> Ollama (nomic-embed-text + llama3.2:3b)

How it works:
  - Checks whether local Ollama (with llama3.2:3b + nomic-embed-text), ChromaDB FAQ chunks,
    and the ASP.NET Core backend (http://localhost:5006) are running.
  - If any live dependency is offline, tests skip cleanly so offline/CI unit suites never fail.
  - When all local services are running, exercises RAG, MCP, Mixed, and /api/knowledge/ask live.
"""

# Cell 1: imports
from fastapi.testclient import TestClient
import httpx
import pytest

from app import config
from app.main import app
from app.services.vector_store import check_vector_store_health
from tests.auth_helpers import auth_header_user

BACKEND_URL = "http://localhost:5006"


# Cell 2: live service readiness check (auto-skips if any local service is offline)
def require_live_stack() -> None:
    # Step 1: check Ollama + configured chat model
    try:
        ollama_res = httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3.0)
        if ollama_res.status_code != 200:
            pytest.skip("Local Ollama is not healthy; skipping live chatbot integration test.")
        names = [item.get("name", "") for item in ollama_res.json().get("models", [])]
        if not any(name == config.OLLAMA_MODEL or name.startswith(config.OLLAMA_MODEL + ":") for name in names):
            pytest.skip(f"Ollama model '{config.OLLAMA_MODEL}' is not installed; skipping live test.")
    except httpx.HTTPError:
        pytest.skip("Local Ollama is not running; skipping live chatbot integration test.")

    # Step 2: check ASP.NET Core development backend
    try:
        backend_res = httpx.get(f"{BACKEND_URL}/api/categories?isActive=true", timeout=3.0)
        if backend_res.status_code != 200:
            pytest.skip("ASP.NET Core backend is not healthy; skipping live chatbot integration test.")
    except httpx.HTTPError:
        pytest.skip("ASP.NET Core backend is not running on port 5006; skipping live test.")

    # Step 3: check ChromaDB FAQ store has ingested chunks
    store_health = check_vector_store_health()
    if store_health.get("chroma_status") != "ok" or store_health.get("chunk_count", 0) == 0:
        pytest.skip("ChromaDB FAQ store is empty or unavailable; skipping live test.")


# Cell 3: live end-to-end tests across RAG, MCP, Mixed, and existing /api/knowledge/ask


def test_live_chatbot_rag_mcp_and_mixed_end_to_end():
    # Step 1: ensure Ollama, ASP.NET Core, and ChromaDB are live
    require_live_stack()

    headers = auth_header_user()
    with TestClient(app) as client:
        # Step 2: Knowledge-based (RAG) question via POST /api/ai/chat
        rag_resp = client.post(
            "/api/ai/chat",
            json={"message": "What is the return policy?"},
            headers=headers,
        )
        assert rag_resp.status_code == 200
        rag_answer = rag_resp.json()["assistant_message"]
        assert rag_answer and len(rag_answer) > 10
        assert any(word in rag_answer.lower() for word in ("return", "order", "refund", "policy"))

        # Step 3: Live catalog (MCP) question via POST /api/ai/chat
        mcp_resp = client.post(
            "/api/ai/chat",
            json={"message": "What laptops are available?"},
            headers=headers,
        )
        assert mcp_resp.status_code == 200
        mcp_answer = mcp_resp.json()["assistant_message"]
        assert "laptop" in mcp_answer.lower()
        assert "2500" in mcp_answer or "2,500" in mcp_answer

        # Step 4: Live category (MCP) question via POST /api/ai/chat
        cat_resp = client.post(
            "/api/ai/chat",
            json={"message": "What categories do you have?"},
            headers=headers,
        )
        assert cat_resp.status_code == 200
        cat_answer = cat_resp.json()["assistant_message"]
        assert "electronics" in cat_answer.lower()
        assert "qa cat" not in cat_answer.lower()

        # Step 5: Mixed (MCP + RAG) question via POST /api/ai/chat
        mixed_resp = client.post(
            "/api/ai/chat",
            json={"message": "Show me available laptops and explain the return policy."},
            headers=headers,
        )
        assert mixed_resp.status_code == 200
        mixed_answer = mixed_resp.json()["assistant_message"]
        assert "store catalog" in mixed_answer.lower()
        assert "laptop" in mixed_answer.lower()
        assert "store policy" in mixed_answer.lower()
        assert any(word in mixed_answer.lower() for word in ("return", "order", "refund", "policy"))

        # Step 6: Existing dedicated RAG endpoint POST /api/knowledge/ask still works untouched
        kb_resp = client.post(
            "/api/knowledge/ask",
            json={"question": "How long does standard shipping take?"},
            headers=headers,
        )
        assert kb_resp.status_code == 200
        kb_body = kb_resp.json()
        assert kb_body["found"] is True
        assert len(kb_body["sources"]) >= 1
        assert "3" in kb_body["answer"] and "5" in kb_body["answer"]
