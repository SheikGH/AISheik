"""
Hardening Phase 4 Unit 4 — restart recovery and AI integration validation.

Uses a temporary SQLite file only (never data/checkpoints/langgraph.sqlite).
External LLM/RAG/MCP boundaries are mocked so this suite runs offline in CI.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.graph.checkpointer import get_active_backend
from app.graph.workflow import build_chat_graph, get_conversation_checkpoint
from app.main import app
from tests.auth_helpers import auth_header_user, configure_internal_jwt
from tests.conftest import HeaderClient

USER_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
USER_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


def _enable_temp_sqlite(monkeypatch, tmp_path: Path) -> Path:
    db_path = tmp_path / "phase4-unit4.sqlite"
    # Guard: never point at the developer's real learning DB
    assert "data/checkpoints/langgraph.sqlite" not in str(db_path).replace("\\", "/")
    configure_internal_jwt(monkeypatch)
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "sqlite")
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_SQLITE_PATH", db_path)
    return db_path


# --- 1) Restart recovery through FastAPI lifespan ---


def test_fastapi_sqlite_survives_clean_shutdown_and_restart(tmp_path, monkeypatch):
    db_path = _enable_temp_sqlite(monkeypatch, tmp_path)
    fake_ask = AsyncMock(side_effect=["Turn1-reply", "Turn2-reply", "Turn3-after-restart"])
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    conv = "restart-conv-1"

    # Process 1: multi-turn conversation
    with TestClient(app) as raw:
        assert get_active_backend() == "sqlite"
        client = HeaderClient(raw, auth_header_user(USER_A))
        r1 = client.post("/api/ai/chat", json={"message": "Hello", "conversation_id": conv})
        assert r1.status_code == 200
        assert r1.json()["conversation_id"] == conv
        r2 = client.post("/api/ai/chat", json={"message": "Remember me", "conversation_id": conv})
        assert r2.status_code == 200
        assert fake_ask.call_args_list[1].args[0][0].content == "Hello"
    assert get_active_backend() is None
    assert db_path.exists()

    # Process 2: same SQLite path — resume without client history
    fake_ask.side_effect = ["Turn3-after-restart"]
    with TestClient(app) as raw:
        assert get_active_backend() == "sqlite"
        client = HeaderClient(raw, auth_header_user(USER_A))
        r3 = client.post("/api/ai/chat", json={"message": "Still here?", "conversation_id": conv})
        assert r3.status_code == 200
        assert r3.json()["assistant_message"] == "Turn3-after-restart"
        # No duplication: model sees prior two turns only
        history = fake_ask.call_args.args[0]
        assert [m.content for m in history] == [
            "Hello",
            "Turn1-reply",
            "Remember me",
            "Turn2-reply",
        ]

        owned = f"{USER_A}:{conv}"
        import anyio

        async def _load():
            return await get_conversation_checkpoint(owned_thread_id=owned)

        saved = anyio.run(_load)
        assert len(saved["messages"]) == 6
        assert saved["user_id"] == USER_A
        assert saved["conversation_id"] == conv


def test_new_conversation_independent_after_restart(tmp_path, monkeypatch):
    _enable_temp_sqlite(monkeypatch, tmp_path)
    fake_ask = AsyncMock(side_effect=["Old", "Fresh"])
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    with TestClient(app) as raw:
        client = HeaderClient(raw, auth_header_user(USER_A))
        assert client.post(
            "/api/ai/chat", json={"message": "Old thread", "conversation_id": "old-1"}
        ).status_code == 200

    with TestClient(app) as raw:
        client = HeaderClient(raw, auth_header_user(USER_A))
        r_new = client.post(
            "/api/ai/chat", json={"message": "Brand new", "conversation_id": "new-1"}
        )
        assert r_new.status_code == 200
        history = fake_ask.call_args.args[0]
        assert history == []


# --- 2) Ownership after restart ---


def test_other_user_cannot_resume_after_restart(tmp_path, monkeypatch):
    _enable_temp_sqlite(monkeypatch, tmp_path)
    fake_ask = AsyncMock(side_effect=["Secret-A", "B-start", "A-resume"])
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)
    conv = "shared-after-restart"

    with TestClient(app) as raw:
        client_a = HeaderClient(raw, auth_header_user(USER_A))
        assert client_a.post(
            "/api/ai/chat", json={"message": "Private", "conversation_id": conv}
        ).status_code == 200

    with TestClient(app) as raw:
        client_b = HeaderClient(raw, auth_header_user(USER_B))
        r_b = client_b.post(
            "/api/ai/chat", json={"message": "Guess", "conversation_id": conv}
        )
        assert r_b.status_code == 200
        # User B starts an independent thread — no User A history
        history_b = fake_ask.call_args.args[0]
        assert history_b == []
        assert "Private" not in [m.content for m in history_b]

        client_a = HeaderClient(raw, auth_header_user(USER_A))
        r_a = client_a.post(
            "/api/ai/chat", json={"message": "Continue", "conversation_id": conv}
        )
        assert r_a.status_code == 200
        history_a = fake_ask.call_args.args[0]
        assert [m.content for m in history_a] == ["Private", "Secret-A"]


def test_ownership_mismatch_still_403_after_restart(tmp_path, monkeypatch):
    _enable_temp_sqlite(monkeypatch, tmp_path)
    fake_ask = AsyncMock(side_effect=["First", "Should-not-run"])
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)
    conv = "corrupt-after-restart"

    with TestClient(app) as raw:
        client = HeaderClient(raw, auth_header_user(USER_A))
        assert client.post(
            "/api/ai/chat", json={"message": "Hi", "conversation_id": conv}
        ).status_code == 200

    # Restart, then corrupt ownership under the owned key
    with TestClient(app) as raw:
        import anyio

        graph = build_chat_graph()
        thread = f"{USER_A}:{conv}"

        async def corrupt():
            await graph.aupdate_state(
                {"configurable": {"thread_id": thread}},
                {"user_id": USER_B},
            )

        anyio.run(corrupt)

        client = HeaderClient(raw, auth_header_user(USER_A))
        denied = client.post(
            "/api/ai/chat", json={"message": "Again", "conversation_id": conv}
        )
        assert denied.status_code == 403
        assert fake_ask.await_count == 1


# --- 3) AI integration regressions with SQLite enabled ---


def test_sqlite_four_route_langgraph_still_works(tmp_path, monkeypatch):
    _enable_temp_sqlite(monkeypatch, tmp_path)
    fake_general = AsyncMock(return_value="Hello shopper")
    fake_retrieve = AsyncMock(
        return_value=[
            {
                "content": "Standard shipping takes 3 to 5 business days.",
                "source": "shipping-faq.md",
                "source_path": "faq/shipping-faq.md",
                "document_type": "faq",
                "chunk_index": 0,
                "score": 0.9,
            }
        ]
    )
    fake_grounded = AsyncMock(return_value="Standard shipping takes 3 to 5 business days [1].")
    fake_mcp = AsyncMock(
        return_value={
            "answer": "We have Laptop in stock for $2,500.00.",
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

    conv = "sqlite-four-route"
    with TestClient(app) as raw:
        client = HeaderClient(raw, auth_header_user(USER_A))
        assert client.post(
            "/api/ai/chat", json={"message": "Hi", "conversation_id": conv}
        ).json()["assistant_message"] == "Hello shopper"

        rag = client.post(
            "/api/ai/chat",
            json={"message": "How long does standard shipping take?", "conversation_id": conv},
        )
        assert rag.status_code == 200
        assert "3 to 5" in rag.json()["assistant_message"]

        mcp = client.post(
            "/api/ai/chat",
            json={"message": "What laptops are available?", "conversation_id": conv},
        )
        assert mcp.status_code == 200
        assert "Laptop" in mcp.json()["assistant_message"]

        mixed = client.post(
            "/api/ai/chat",
            json={
                "message": "Show me available laptops and how long does shipping take?",
                "conversation_id": conv,
            },
        )
        assert mixed.status_code == 200
        body = mixed.json()
        assert "Store Catalog:" in body["assistant_message"]
        assert "Store Policy & FAQ:" in body["assistant_message"]

        import anyio

        async def _load():
            return await get_conversation_checkpoint(owned_thread_id=f"{USER_A}:{conv}")

        saved = anyio.run(_load)
        assert len(saved["messages"]) == 8
        assert saved["route"] == "mixed"


def test_sqlite_does_not_break_feedback_route_contract(tmp_path, monkeypatch):
    """Feedback path remains JWT-only upload; ownership is ASP.NET's job."""
    _enable_temp_sqlite(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "app.api.routes.submit_run_feedback",
        lambda *args, **kwargs: {"accepted": True, "reason": "ok"},
    )
    with TestClient(app) as raw:
        client = HeaderClient(raw, auth_header_user(USER_A))
        response = client.post(
            "/api/ai/feedback",
            json={"run_id": "run-unit4", "rating": "up"},
        )
        assert response.status_code == 200
        assert response.json()["accepted"] is True
