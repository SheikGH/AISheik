"""
Hardening Phase 4 Unit 2 — durable SQLite checkpointer, ownership, and lifecycle.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import AsyncMock

import aiosqlite
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.graph.checkpointer import (
    CheckpointerInitError,
    get_active_backend,
    get_checkpointer,
    init_checkpointer,
    shutdown_checkpointer,
)
from app.graph.workflow import (
    CheckpointOwnershipError,
    assert_checkpoint_owner_before_resume,
    get_conversation_checkpoint,
    run_chat_graph,
)
from app.main import app
from tests.auth_helpers import auth_header_user, configure_internal_jwt
from tests.conftest import HeaderClient


async def _sqlite_saver(tmp_path: Path) -> AsyncSqliteSaver:
    db_path = tmp_path / "unit.sqlite"
    conn = await aiosqlite.connect(str(db_path))
    saver = AsyncSqliteSaver(conn)
    await saver.setup()
    return saver


# --- Persistence ---


async def test_sqlite_checkpoint_survives_reopen(tmp_path):
    db_path = tmp_path / "persist.sqlite"
    fake = AsyncMock(side_effect=["Hello!", "Welcome back"])
    user = "user-persist"
    conv = "conv-persist"
    thread = f"{user}:{conv}"

    conn1 = await aiosqlite.connect(str(db_path))
    saver1 = AsyncSqliteSaver(conn1)
    await saver1.setup()
    await run_chat_graph(
        "Hi",
        conv,
        general_chat_fn=fake,
        checkpointer=saver1,
        thread_id=thread,
        user_id=user,
    )
    await conn1.close()

    conn2 = await aiosqlite.connect(str(db_path))
    saver2 = AsyncSqliteSaver(conn2)
    await saver2.setup()
    turn2 = await run_chat_graph(
        "Again",
        conv,
        history_messages=None,
        general_chat_fn=fake,
        checkpointer=saver2,
        thread_id=thread,
        user_id=user,
    )
    await conn2.close()

    assert [msg.content for msg in turn2["messages"]] == [
        "Hi",
        "Hello!",
        "Again",
        "Welcome back",
    ]
    # Resume used checkpoint history (no client history) — not duplicated
    sent = fake.call_args_list[1].args[0]
    assert [msg.content for msg in sent] == ["Hi", "Hello!"]


async def test_sqlite_new_conversation_is_independent(tmp_path):
    saver = await _sqlite_saver(tmp_path)
    fake = AsyncMock(side_effect=["A1", "B1"])
    user = "user-ind"
    await run_chat_graph(
        "Hi A",
        "conv-a",
        general_chat_fn=fake,
        checkpointer=saver,
        thread_id=f"{user}:conv-a",
        user_id=user,
    )
    turn_b = await run_chat_graph(
        "Hi B",
        "conv-b",
        general_chat_fn=fake,
        checkpointer=saver,
        thread_id=f"{user}:conv-b",
        user_id=user,
    )
    assert [msg.content for msg in turn_b["messages"]] == ["Hi B", "B1"]
    await saver.conn.close()


async def test_sqlite_serializes_langchain_message_types(tmp_path, monkeypatch):
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
    saver = await _sqlite_saver(tmp_path)
    user = "user-serde"
    conv = "conv-serde"
    thread = f"{user}:{conv}"

    history = [
        SystemMessage(content="Be helpful"),
        HumanMessage(content="Hi"),
        AIMessage(content="Hello"),
        ToolMessage(content="tool-result", tool_call_id="call-1"),
    ]
    fake = AsyncMock(return_value="Done")
    result = await run_chat_graph(
        "Next",
        conv,
        history_messages=history,
        general_chat_fn=fake,
        checkpointer=saver,
        thread_id=thread,
        user_id=user,
    )
    saved = await get_conversation_checkpoint(owned_thread_id=thread, checkpointer=saver)
    types = [type(m).__name__ for m in saved["messages"]]
    assert "SystemMessage" in types
    assert "HumanMessage" in types
    assert "AIMessage" in types
    assert "ToolMessage" in types
    assert result["user_id"] == user
    await saver.conn.close()


# --- Isolation / ownership ---


async def test_same_public_conversation_id_isolated_per_user_sqlite(tmp_path):
    saver = await _sqlite_saver(tmp_path)
    fake = AsyncMock(side_effect=["From A", "From B", "A again"])
    conv = "shared-public"
    await run_chat_graph(
        "Hi",
        conv,
        general_chat_fn=fake,
        checkpointer=saver,
        thread_id=f"user-a:{conv}",
        user_id="user-a",
    )
    await run_chat_graph(
        "Hi",
        conv,
        general_chat_fn=fake,
        checkpointer=saver,
        thread_id=f"user-b:{conv}",
        user_id="user-b",
    )
    turn_a2 = await run_chat_graph(
        "Again",
        conv,
        general_chat_fn=fake,
        checkpointer=saver,
        thread_id=f"user-a:{conv}",
        user_id="user-a",
    )
    assert [msg.content for msg in turn_a2["messages"]] == ["Hi", "From A", "Again", "A again"]
    await saver.conn.close()


async def test_mismatched_checkpoint_user_id_rejected_before_ainvoke(tmp_path):
    saver = await _sqlite_saver(tmp_path)
    fake = AsyncMock(side_effect=["Owned by A", "Should not run"])
    conv = "conv-own"
    thread = f"user-a:{conv}"
    await run_chat_graph(
        "Hi",
        conv,
        general_chat_fn=fake,
        checkpointer=saver,
        thread_id=thread,
        user_id="user-a",
    )

    # Corrupt ownership stamp while keeping the same owned key (simulates unverifiable/mismatch)
    from app.graph.workflow import build_chat_graph

    graph = build_chat_graph(checkpointer=saver)
    await graph.aupdate_state(
        {"configurable": {"thread_id": thread}},
        {"user_id": "user-b"},
    )

    with pytest.raises(CheckpointOwnershipError, match="does not match"):
        await run_chat_graph(
            "Steal",
            conv,
            general_chat_fn=fake,
            checkpointer=saver,
            thread_id=thread,
            user_id="user-a",
        )
    assert fake.await_count == 1
    await saver.conn.close()


async def test_blank_checkpoint_user_id_rejected_before_resume():
    class Snap:
        values = {
            "messages": [HumanMessage(content="x")],
            "user_id": "",
            "conversation_id": "c1",
        }

    with pytest.raises(CheckpointOwnershipError, match="could not be verified"):
        assert_checkpoint_owner_before_resume(Snap(), "user-a", conversation_id="c1")


async def test_blank_checkpoint_conversation_id_rejected_before_resume():
    class Snap:
        values = {
            "messages": [HumanMessage(content="x")],
            "user_id": "user-a",
            "conversation_id": "",
        }

    with pytest.raises(CheckpointOwnershipError, match="could not be verified"):
        assert_checkpoint_owner_before_resume(Snap(), "user-a", conversation_id="c1")


async def test_mismatched_stored_conversation_id_rejected_before_resume():
    class Snap:
        values = {
            "messages": [HumanMessage(content="x")],
            "user_id": "user-a",
            "conversation_id": "other-conv",
        }

    with pytest.raises(CheckpointOwnershipError, match="does not match"):
        assert_checkpoint_owner_before_resume(Snap(), "user-a", conversation_id="c1")


async def test_thread_id_mismatch_with_user_fails_closed():
    with pytest.raises(ValueError, match="does not match"):
        await run_chat_graph(
            "Hi",
            "c1",
            general_chat_fn=AsyncMock(return_value="x"),
            checkpointer=InMemorySaver(),
            thread_id="other-user:c1",
            user_id="user-a",
        )


def test_client_extra_thread_id_and_user_id_rejected_with_422(client, monkeypatch):
    fake = AsyncMock(return_value="OK")
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake)

    response = client.post(
        "/api/ai/chat",
        json={
            "message": "Hi",
            "conversation_id": "client-try",
            "thread_id": "evil:client-try",
            "user_id": "attacker",
        },
    )
    assert response.status_code == 422
    assert fake.await_count == 0


# --- Lifecycle ---


async def test_init_checkpointer_memory_and_shutdown(monkeypatch):
    await shutdown_checkpointer()
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "memory")
    saver = await init_checkpointer()
    assert get_active_backend() == "memory"
    assert get_checkpointer() is saver
    await shutdown_checkpointer()
    assert get_active_backend() is None


async def test_init_sqlite_and_shutdown(tmp_path, monkeypatch):
    await shutdown_checkpointer()
    db_path = tmp_path / "life.sqlite"
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "sqlite")
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_SQLITE_PATH", db_path)
    saver = await init_checkpointer()
    assert get_active_backend() == "sqlite"
    assert db_path.exists()
    await shutdown_checkpointer()
    assert get_active_backend() is None


async def test_sqlite_init_failure_does_not_fall_back_to_memory(tmp_path, monkeypatch):
    await shutdown_checkpointer()
    bad_path = tmp_path / "missing-parent" / "nope" / "x.sqlite"
    # Make parent a file so mkdir/connect fails
    blocker = tmp_path / "missing-parent"
    blocker.write_text("not-a-dir", encoding="utf-8")
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "sqlite")
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_SQLITE_PATH", bad_path)
    with pytest.raises(CheckpointerInitError):
        await init_checkpointer()
    assert get_active_backend() is None


def test_fastapi_lifespan_initializes_memory_checkpointer(monkeypatch):
    configure_internal_jwt(monkeypatch)
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "memory")
    with TestClient(app) as raw:
        client = HeaderClient(raw, auth_header_user())
        root = client.get("/")
        assert root.status_code == 200
        assert root.json()["checkpointer_backend"] == "memory"
    assert get_active_backend() is None


def test_fastapi_lifespan_sqlite_init_failure_is_visible(tmp_path, monkeypatch):
    configure_internal_jwt(monkeypatch)
    blocker = tmp_path / "not-dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "sqlite")
    monkeypatch.setattr(
        "app.config.LANGGRAPH_CHECKPOINT_SQLITE_PATH",
        blocker / "db.sqlite",
    )
    with pytest.raises(CheckpointerInitError):
        with TestClient(app):
            pass
