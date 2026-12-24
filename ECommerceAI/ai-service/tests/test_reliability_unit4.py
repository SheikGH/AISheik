"""
Phase 8 Unit 4 — offline reliability / concurrency tests.

No Ollama. Covers deadline, cancel+rollback, MCP semaphore, thread locks,
ownership 403, and ContextVar reset.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest
from app.auth.internal_jwt import AuthenticatedPrincipal
from app.graph.thread_locks import (
    owned_thread_checkpoint_lock,
    reset_thread_locks_for_tests,
    thread_lock_registry_size,
)
from app.graph.workflow import CheckpointOwnershipError, get_conversation_checkpoint, run_chat_graph
from app.models.schemas import ChatRequest
from app.observability.ai_metrics import bind_ai_metrics, get_ai_metrics, reset_ai_metrics
from app.observability.deadline import (
    bind_chat_deadline,
    clamp_timeout,
    remaining_work_seconds,
    reset_chat_deadline,
)
from app.services.chat_service import run_chat
from app.services.exceptions import ChatDeadlineExceeded, McpUnavailableError
from app.services.mcp_client import (
    get_mcp_semaphore,
    mcp_semaphore_locked_count,
    reset_mcp_semaphore_for_tests,
    run_with_mcp_tools,
)


def make_principal(user_id: str = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa") -> AuthenticatedPrincipal:
    return AuthenticatedPrincipal(
        subject=user_id,
        user_id=user_id,
        email="user@example.com",
        roles=("User",),
        correlation_id="corr-u4",
        is_service=False,
    )


async def _echo_general(history, question):
    return f"echo:{question}"


# --- deadline helpers ---


def test_clamp_timeout_respects_remaining_work(monkeypatch):
    monkeypatch.setattr("app.config.CHAT_CLEANUP_RESERVE_SECONDS", 1.0)
    token = bind_chat_deadline(3.0)
    try:
        assert remaining_work_seconds() is not None
        assert clamp_timeout(60.0) <= 2.0 + 0.05
    finally:
        reset_chat_deadline(token)


# --- total deadline + rollback ---


async def test_chat_deadline_raises_and_resets_metrics(monkeypatch):
    monkeypatch.setattr("app.config.CHAT_DEADLINE_SECONDS", 0.25)
    monkeypatch.setattr("app.config.CHAT_CLEANUP_RESERVE_SECONDS", 0.05)

    async def slow_graph(**_kwargs):
        await asyncio.sleep(1.0)
        return {"final_answer": "late", "route": "general", "rag_sources": []}

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", slow_graph)
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)

    with pytest.raises(ChatDeadlineExceeded):
        await run_chat(ChatRequest(message="Hi", conversation_id="deadline-1"), principal=make_principal())

    assert get_ai_metrics() is None


async def test_timeout_triggers_checkpoint_rollback(monkeypatch):
    user = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    conv = "rollback-timeout"
    thread = f"{user}:{conv}"

    monkeypatch.setattr("app.config.CHAT_DEADLINE_SECONDS", 0.35)
    monkeypatch.setattr("app.config.CHAT_CLEANUP_RESERVE_SECONDS", 0.1)

    async def hang(_history, _question):
        await asyncio.sleep(5.0)
        return "should-not-persist"

    async def slow_graph(**_kwargs):
        await asyncio.sleep(2.0)
        return {"final_answer": "late", "route": "general", "rag_sources": []}

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", slow_graph)
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)

    with pytest.raises(ChatDeadlineExceeded):
        await run_chat(
            ChatRequest(message="Will roll back", conversation_id=conv),
            principal=make_principal(user),
        )
    assert get_ai_metrics() is None

    # Direct cancel path: unanswered HumanMessage must be removed
    task = asyncio.create_task(
        run_chat_graph(
            question="Will roll back",
            conversation_id=conv,
            history_messages=[],
            general_chat_fn=hang,
            thread_id=thread,
            user_id=user,
        )
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    checkpoint = await get_conversation_checkpoint(owned_thread_id=thread)
    messages = checkpoint.get("messages") or []
    assert not any(
        getattr(msg, "type", None) == "human" and "Will roll back" in str(msg.content) for msg in messages
    )


async def test_task_cancellation_triggers_rollback():
    user = "cccccccc-cccc-cccc-cccc-cccccccccccc"
    conv = "cancel-rollback"
    thread = f"{user}:{conv}"

    async def hang(_history, _question):
        await asyncio.sleep(5.0)
        return "nope"

    # Seed a successful turn first so the thread has durable history
    await run_chat_graph(
        question="Hello",
        conversation_id=conv,
        history_messages=[],
        general_chat_fn=_echo_general,
        thread_id=thread,
        user_id=user,
    )

    task = asyncio.create_task(
        run_chat_graph(
            question="Cancel me",
            conversation_id=conv,
            history_messages=[],
            general_chat_fn=hang,
            thread_id=thread,
            user_id=user,
        )
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    checkpoint = await get_conversation_checkpoint(owned_thread_id=thread)
    texts = [str(getattr(msg, "content", "")) for msg in (checkpoint.get("messages") or [])]
    assert "Cancel me" not in texts
    assert any("Hello" in text for text in texts)


# --- MCP semaphore ---


async def test_mcp_concurrency_never_exceeds_limit(monkeypatch):
    monkeypatch.setattr("app.config.MCP_ENABLED", True)
    monkeypatch.setattr("app.config.MCP_MAX_INFLIGHT", 2)
    reset_mcp_semaphore_for_tests()

    peak = {"value": 0}
    hold = asyncio.Event()
    sem = get_mcp_semaphore()

    async def worker():
        await asyncio.wait_for(sem.acquire(), timeout=2.0)
        try:
            peak["value"] = max(peak["value"], mcp_semaphore_locked_count())
            await hold.wait()
        finally:
            sem.release()

    tasks = [asyncio.create_task(worker()) for _ in range(3)]
    await asyncio.sleep(0.05)
    assert peak["value"] <= 2
    assert mcp_semaphore_locked_count() == 2
    hold.set()
    await asyncio.gather(*tasks)
    assert mcp_semaphore_locked_count() == 0


async def test_mcp_cancel_releases_semaphore(monkeypatch):
    monkeypatch.setattr("app.config.MCP_ENABLED", True)
    monkeypatch.setattr("app.config.MCP_MAX_INFLIGHT", 2)
    monkeypatch.setattr("app.config.MCP_TIMEOUT_SECONDS", 5.0)
    reset_mcp_semaphore_for_tests()

    # Force build params / stdio to hang after semaphore is acquired
    async def hang_forever(*_args, **_kwargs):
        await asyncio.sleep(30)
        raise AssertionError("should have been cancelled")

    monkeypatch.setattr(
        "app.services.mcp_client.build_mcp_server_params",
        lambda: object(),
    )

    class FakeStdio:
        async def __aenter__(self):
            await hang_forever()
            return (None, None)

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr("app.services.mcp_client.stdio_client", lambda _params: FakeStdio())

    task = asyncio.create_task(run_with_mcp_tools(lambda tools: asyncio.sleep(0)))
    await asyncio.sleep(0.05)
    assert mcp_semaphore_locked_count() == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert mcp_semaphore_locked_count() == 0


async def test_mcp_acquire_deadline_exhausted_degrades(monkeypatch):
    monkeypatch.setattr("app.config.MCP_ENABLED", True)
    monkeypatch.setattr("app.config.MCP_MAX_INFLIGHT", 1)
    reset_mcp_semaphore_for_tests()
    token = bind_chat_deadline(0.01)
    try:
        await asyncio.sleep(0.02)
        with pytest.raises(McpUnavailableError):
            await run_with_mcp_tools(lambda tools: asyncio.sleep(0))
    finally:
        reset_chat_deadline(token)


# --- thread locks ---


async def test_same_thread_overlapping_turns_serialize():
    thread = "user-1:conv-lock"
    active = 0
    peak = 0
    events = []

    async def critical():
        nonlocal active, peak
        async with owned_thread_checkpoint_lock(thread):
            active += 1
            peak = max(peak, active)
            events.append("enter")
            await asyncio.sleep(0.05)
            events.append("leave")
            active -= 1

    await asyncio.gather(critical(), critical())
    assert peak == 1
    assert events == ["enter", "leave", "enter", "leave"]


async def test_different_threads_remain_concurrent():
    started = asyncio.Event()
    release = asyncio.Event()
    concurrent = {"value": False}

    async def hold(thread_id: str, signal_start: bool):
        async with owned_thread_checkpoint_lock(thread_id):
            if signal_start:
                started.set()
                await release.wait()
            else:
                await started.wait()
                concurrent["value"] = True
                release.set()

    await asyncio.gather(hold("u:a", True), hold("u:b", False))
    assert concurrent["value"] is True


async def test_thread_lock_registry_prunes(monkeypatch):
    monkeypatch.setattr("app.config.CHECKPOINT_THREAD_LOCK_CACHE_SIZE", 16)
    reset_thread_locks_for_tests()

    for index in range(24):
        async with owned_thread_checkpoint_lock(f"user:conv-{index}"):
            pass

    assert thread_lock_registry_size() <= 16


# --- ownership ---


async def test_ownership_mismatch_still_forbidden():
    from app.graph.workflow import build_chat_graph

    owner = "dddddddd-dddd-dddd-dddd-dddddddddddd"
    conv = "owned-conv"
    thread = f"{owner}:{conv}"

    await run_chat_graph(
        question="Mine",
        conversation_id=conv,
        history_messages=[],
        general_chat_fn=_echo_general,
        thread_id=thread,
        user_id=owner,
    )

    # Corrupt stored owner stamp on the same owned key (fail-closed before ainvoke)
    graph = build_chat_graph()
    await graph.aupdate_state(
        {"configurable": {"thread_id": thread}},
        {"user_id": "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"},
    )

    with pytest.raises(CheckpointOwnershipError):
        await run_chat_graph(
            question="Steal",
            conversation_id=conv,
            history_messages=[],
            general_chat_fn=_echo_general,
            thread_id=thread,
            user_id=owner,
        )


async def test_ownership_mismatch_http_403(client, monkeypatch):
    async def deny(**_kwargs):
        raise CheckpointOwnershipError("Conversation checkpoint ownership does not match the authenticated user.")

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", deny)
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)

    response = client.post("/api/ai/chat", json={"message": "Hi", "conversation_id": "x"})
    assert response.status_code == 403


async def test_deadline_http_504(client, monkeypatch):
    monkeypatch.setattr("app.config.CHAT_DEADLINE_SECONDS", 0.2)
    monkeypatch.setattr("app.config.CHAT_CLEANUP_RESERVE_SECONDS", 0.05)

    async def slow(**_kwargs):
        await asyncio.sleep(1.0)
        return {"final_answer": "late", "route": "general", "rag_sources": []}

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", slow)
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)

    response = client.post("/api/ai/chat", json={"message": "Hi", "conversation_id": "slow"})
    assert response.status_code == 504


# --- ContextVar reset ---


async def test_metrics_reset_after_success_and_failure(monkeypatch):
    monkeypatch.setattr(
        "app.services.chat_service.run_chat_graph",
        AsyncMock(return_value={"final_answer": "ok", "route": "general", "rag_sources": []}),
    )
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)

    await run_chat(ChatRequest(message="Hi", conversation_id="ok-1"), principal=make_principal())
    assert get_ai_metrics() is None

    async def boom(**_kwargs):
        raise RuntimeError("fail")

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", boom)
    with pytest.raises(RuntimeError):
        await run_chat(ChatRequest(message="Hi", conversation_id="fail-1"), principal=make_principal())
    assert get_ai_metrics() is None

    # Explicit bind then reset path
    token = bind_ai_metrics("x")
    assert get_ai_metrics() is not None
    reset_ai_metrics(token)
    assert get_ai_metrics() is None
