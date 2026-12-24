"""
Hardening Phase 4 Unit 3 — HTTP security matrix and cross-user SQLite isolation.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.graph.checkpointer import get_active_backend
from app.graph.workflow import build_chat_graph
from app.main import app
from tests.auth_helpers import auth_header_user, configure_internal_jwt
from tests.conftest import HeaderClient


USER_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
USER_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


@pytest.fixture
def chat_client(monkeypatch):
    configure_internal_jwt(monkeypatch)
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "memory")
    monkeypatch.setattr("app.services.chat_service.ask_langchain", AsyncMock(return_value="OK"))
    with TestClient(app) as raw:
        yield HeaderClient(raw, auth_header_user(USER_A))


# --- HTTP 422 / 400 ---


def test_http_422_rejects_client_thread_id(chat_client):
    response = chat_client.post(
        "/api/ai/chat",
        json={"message": "Hi", "conversation_id": "c1", "thread_id": f"{USER_B}:c1"},
    )
    assert response.status_code == 422


def test_http_422_rejects_client_user_id(chat_client):
    response = chat_client.post(
        "/api/ai/chat",
        json={"message": "Hi", "conversation_id": "c1", "user_id": USER_B},
    )
    assert response.status_code == 422


def test_http_422_rejects_unknown_field(chat_client):
    response = chat_client.post(
        "/api/ai/chat",
        json={"message": "Hi", "conversation_id": "c1", "owned_thread_id": "x"},
    )
    assert response.status_code == 422


def test_http_400_rejects_malformed_conversation_id(chat_client):
    for bad in ("bad:id", "has space", "a/b", "c\\d", "x" * 129):
        response = chat_client.post(
            "/api/ai/chat",
            json={"message": "Hi", "conversation_id": bad},
        )
        assert response.status_code == 400, bad


def test_http_200_accepts_supported_fields_only(chat_client):
    response = chat_client.post(
        "/api/ai/chat",
        json={
            "message": "Hi",
            "conversation_id": "supported-1",
            "conversation_history": [{"role": "user", "content": "Earlier"}],
        },
    )
    assert response.status_code == 200
    assert response.json()["conversation_id"] == "supported-1"


# --- HTTP 403 ownership ---


def test_http_403_when_checkpoint_user_mismatched(chat_client, monkeypatch):
    monkeypatch.setattr(
        "app.services.chat_service.ask_langchain",
        AsyncMock(side_effect=["First", "Should not run"]),
    )
    conv = "own-mismatch-http"
    first = chat_client.post("/api/ai/chat", json={"message": "Hi", "conversation_id": conv})
    assert first.status_code == 200

    thread = f"{USER_A}:{conv}"
    graph = build_chat_graph()
    # Corrupt ownership stamp under the caller's owned key
    import anyio

    async def corrupt():
        await graph.aupdate_state(
            {"configurable": {"thread_id": thread}},
            {"user_id": USER_B},
        )

    anyio.run(corrupt)

    second = chat_client.post("/api/ai/chat", json={"message": "Again", "conversation_id": conv})
    assert second.status_code == 403
    assert "ownership" in second.json()["detail"].lower()


def test_http_403_when_checkpoint_conversation_mismatched(chat_client, monkeypatch):
    monkeypatch.setattr(
        "app.services.chat_service.ask_langchain",
        AsyncMock(side_effect=["First", "Should not run"]),
    )
    conv = "conv-mismatch-http"
    first = chat_client.post("/api/ai/chat", json={"message": "Hi", "conversation_id": conv})
    assert first.status_code == 200

    thread = f"{USER_A}:{conv}"
    graph = build_chat_graph()
    import anyio

    async def corrupt():
        await graph.aupdate_state(
            {"configurable": {"thread_id": thread}},
            {"conversation_id": "tampered-id"},
        )

    anyio.run(corrupt)

    second = chat_client.post("/api/ai/chat", json={"message": "Again", "conversation_id": conv})
    assert second.status_code == 403


def test_http_403_when_checkpoint_user_blank(chat_client, monkeypatch):
    monkeypatch.setattr(
        "app.services.chat_service.ask_langchain",
        AsyncMock(side_effect=["First", "Should not run"]),
    )
    conv = "own-blank-http"
    first = chat_client.post("/api/ai/chat", json={"message": "Hi", "conversation_id": conv})
    assert first.status_code == 200

    thread = f"{USER_A}:{conv}"
    graph = build_chat_graph()
    import anyio

    async def corrupt():
        await graph.aupdate_state(
            {"configurable": {"thread_id": thread}},
            {"user_id": ""},
        )

    anyio.run(corrupt)

    second = chat_client.post("/api/ai/chat", json={"message": "Again", "conversation_id": conv})
    assert second.status_code == 403


# --- Cross-user isolation via /api/ai/chat + temp SQLite ---


def test_http_cross_user_isolation_with_temp_sqlite(tmp_path, monkeypatch):
    configure_internal_jwt(monkeypatch)
    db_path = Path(tmp_path) / "iso.sqlite"
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "sqlite")
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_SQLITE_PATH", db_path)
    fake_ask = AsyncMock(side_effect=["From A", "From B", "A remembers", "B alone"])
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    conv = "shared-public-sqlite"
    with TestClient(app) as raw:
        assert get_active_backend() == "sqlite"
        client_a = HeaderClient(raw, auth_header_user(USER_A))
        client_b = HeaderClient(raw, auth_header_user(USER_B))

        r_a1 = client_a.post("/api/ai/chat", json={"message": "Hi A", "conversation_id": conv})
        assert r_a1.status_code == 200
        assert r_a1.json()["assistant_message"] == "From A"

        r_b1 = client_b.post("/api/ai/chat", json={"message": "Hi B", "conversation_id": conv})
        assert r_b1.status_code == 200
        assert r_b1.json()["assistant_message"] == "From B"

        r_a2 = client_a.post("/api/ai/chat", json={"message": "Again A", "conversation_id": conv})
        assert r_a2.status_code == 200
        assert r_a2.json()["assistant_message"] == "A remembers"

        history_a2 = fake_ask.call_args_list[2].args[0]
        assert [m.content for m in history_a2] == ["Hi A", "From A"]

        r_b2 = client_b.post("/api/ai/chat", json={"message": "Again B", "conversation_id": conv})
        assert r_b2.status_code == 200
        history_b2 = fake_ask.call_args_list[3].args[0]
        assert [m.content for m in history_b2] == ["Hi B", "From B"]
        assert "Hi A" not in [m.content for m in history_b2]

    assert get_active_backend() is None
