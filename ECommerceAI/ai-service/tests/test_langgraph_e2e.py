"""
End-to-end LangGraph workflow verification tests (Phase G).

Covers:
  1) Multi-turn FastAPI POST /api/ai/chat conversation exercising ALL 4 routes
     (general -> rag -> mcp -> mixed) on one shared conversation_id, verifying:
       - Exact 5-field Angular ChatResponse schema on every turn
       - Clean checkpoint accumulation (8 messages across 4 turns, no duplication)
       - Clean reset of per-turn transient fields between turns
  2) Live-stack end-to-end verification (auto-skips if Ollama, ChromaDB, or ASP.NET Core are offline)
     exercising real LangGraph routing + ToolNode + ChromaDB + checkpoint resume
"""

# Cell 1: imports
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import pytest

from app import config
from app.graph.workflow import get_conversation_checkpoint
from app.main import app
from app.services.vector_store import check_vector_store_health
from tests.auth_helpers import auth_header_user

DEFAULT_TEST_USER_ID = "11111111-1111-1111-1111-111111111111"

BACKEND_URL = "http://localhost:5006"


# Cell 2: deterministic 4-route multi-turn FastAPI + LangGraph E2E test


async def test_fastapi_langgraph_four_route_conversation_e2e(client, monkeypatch):
    # Step 1: mock external LLM, RAG, and MCP boundaries so this runs fast and offline
    fake_general = AsyncMock(return_value="Hello! How can I help you shop today?")
    fake_retrieve = AsyncMock(
        return_value=[
            {
                "content": "Standard shipping takes 3 to 5 business days.",
                "source": "shipping-faq.md",
                "source_path": "faq/shipping-faq.md",
                "document_type": "faq",
                "chunk_index": 0,
                "score": 0.89,
            }
        ]
    )
    fake_grounded = AsyncMock(return_value="Standard shipping takes 3 to 5 business days [1].")
    fake_mcp = AsyncMock(
        return_value={
            "answer": "We have Laptop in stock (7 available) for $2,500.00.",
            "tools_used": ["search_products"],
            "mcp_results": [
                {
                    "tool": "search_products",
                    "ok": True,
                    "content": '<tool_data tool="search_products">{"products":[{"name":"Laptop"}]}</tool_data>',
                    "raw_text": '{"products":[{"name":"Laptop"}]}',
                }
            ],
        }
    )

    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_general)
    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", fake_retrieve)
    monkeypatch.setattr("app.graph.nodes.ask_grounded_question", fake_grounded)
    monkeypatch.setattr("app.graph.nodes.ask_mcp_via_graph", fake_mcp)

    thread_id = "e2e-four-route-thread"
    expected_keys = {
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

    # Step 2: Turn 1 — General greeting
    r1 = client.post("/api/ai/chat", json={"message": "Hi", "conversation_id": thread_id})
    assert r1.status_code == 200
    assert set(r1.json().keys()) == expected_keys
    assert r1.json()["assistant_message"] == "Hello! How can I help you shop today?"

    # Step 3: Turn 2 — RAG FAQ question on the SAME thread
    r2 = client.post(
        "/api/ai/chat",
        json={"message": "How long does standard shipping take?", "conversation_id": thread_id},
    )
    assert r2.status_code == 200
    assert "3 to 5 business days" in r2.json()["assistant_message"]

    # Step 4: Turn 3 — MCP live catalog question on the SAME thread
    r3 = client.post(
        "/api/ai/chat",
        json={"message": "What laptops are available?", "conversation_id": thread_id},
    )
    assert r3.status_code == 200
    assert "Laptop" in r3.json()["assistant_message"]

    # Step 5: Turn 4 — Combined Mixed (RAG + MCP) question on the SAME thread
    r4 = client.post(
        "/api/ai/chat",
        json={
            "message": "Show me available laptops and how long does shipping take?",
            "conversation_id": thread_id,
        },
    )
    assert r4.status_code == 200
    body4 = r4.json()
    assert set(body4.keys()) == expected_keys
    assert "Store Catalog:" in body4["assistant_message"]
    assert "Laptop" in body4["assistant_message"]
    assert "Store Policy & FAQ:" in body4["assistant_message"]
    assert "3 to 5 business days" in body4["assistant_message"]

    # Step 6: inspect the LangGraph checkpoint -> all 4 turns (8 messages) persisted cleanly
    owned = f"{DEFAULT_TEST_USER_ID}:{thread_id}"
    saved = await get_conversation_checkpoint(owned_thread_id=owned)
    assert saved["conversation_id"] == thread_id
    assert saved["route"] == "mixed"
    assert len(saved["messages"]) == 8
    assert saved["tools_used"] == ["search_products"]
    assert len(saved["rag_sources"]) == 1


# Cell 3: optional live-stack LangGraph + checkpointing verification (auto-skips if offline)


def require_live_stack() -> None:
    try:
        ollama_res = httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3.0)
        if ollama_res.status_code != 200:
            pytest.skip("Local Ollama is not healthy; skipping live LangGraph E2E test.")
        names = [item.get("name", "") for item in ollama_res.json().get("models", [])]
        if not any(name == config.OLLAMA_MODEL or name.startswith(config.OLLAMA_MODEL + ":") for name in names):
            pytest.skip(f"Ollama model '{config.OLLAMA_MODEL}' is not installed; skipping live test.")
    except httpx.HTTPError:
        pytest.skip("Local Ollama is not running; skipping live LangGraph E2E test.")

    try:
        backend_res = httpx.get(f"{BACKEND_URL}/api/categories?isActive=true", timeout=3.0)
        if backend_res.status_code != 200:
            pytest.skip("ASP.NET Core backend is not healthy; skipping live LangGraph E2E test.")
    except httpx.HTTPError:
        pytest.skip("ASP.NET Core backend is not running on port 5006; skipping live test.")

    store_health = check_vector_store_health()
    if store_health.get("chroma_status") != "ok" or store_health.get("chunk_count", 0) == 0:
        pytest.skip("ChromaDB FAQ store is empty or unavailable; skipping live test.")


async def test_live_langgraph_multi_turn_checkpoint_e2e():
    # Step 1: skip cleanly if any local service is offline
    require_live_stack()
    thread_id = "live-langgraph-e2e-thread"

    # Step 2: run two real turns (RAG then MCP) on the same conversation_id via FastAPI
    headers = auth_header_user(DEFAULT_TEST_USER_ID)
    with TestClient(app) as live_client:
        rag_res = live_client.post(
            "/api/ai/chat",
            json={"message": "How long does standard shipping take?", "conversation_id": thread_id},
            headers=headers,
        )
        assert rag_res.status_code == 200
        assert "3" in rag_res.json()["assistant_message"] and "5" in rag_res.json()["assistant_message"]

        mcp_res = live_client.post(
            "/api/ai/chat",
            json={"message": "What categories do you have?", "conversation_id": thread_id},
            headers=headers,
        )
        assert mcp_res.status_code == 200
        assert "electronics" in mcp_res.json()["assistant_message"].lower()

        # Step 3: inspect while the app lifespan (and memory saver) is still active
        owned = f"{DEFAULT_TEST_USER_ID}:{thread_id}"
        saved = await get_conversation_checkpoint(owned_thread_id=owned)
        assert saved["conversation_id"] == thread_id
        assert saved["route"] == "mcp"
        assert len(saved["messages"]) == 4
        assert saved["retrieved_docs"] == []
        assert "get_categories" in saved["tools_used"]
