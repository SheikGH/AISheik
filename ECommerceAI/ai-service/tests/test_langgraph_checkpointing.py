"""
Unit & FastAPI tests for LangGraph checkpointing and conversation state (Phase F + Phase 4).

Covers:
  1) Multi-turn checkpoint resume using owned thread_id (without resending history)
  2) Deduplication when a stateless client (like Angular) resends conversation_history
  3) Strict thread isolation between different owned thread ids
  4) Per-turn reset of transient fields across turns
  5) Checkpoint inspection via get_conversation_checkpoint(*, owned_thread_id=...)
  6) End-to-end FastAPI POST /api/ai/chat multi-turn resume
"""

# Cell 1: imports
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
import pytest

from app.graph.workflow import get_conversation_checkpoint, run_chat_graph
from app.services.exceptions import OllamaConnectionError

USER = "user-checkpoint-1"


def owned(conversation_id: str, user_id: str = USER) -> str:
    return f"{user_id}:{conversation_id}"


# Cell 2: multi-turn checkpoint resume & deduplication tests


async def test_checkpoint_resumes_conversation_by_thread_id_without_client_history():
    saver = InMemorySaver()
    fake_general = AsyncMock(side_effect=["Hi! How can I help?", "Sure, glad to continue!"])
    conv = "conv-resume-1"
    thread = owned(conv)

    turn1 = await run_chat_graph(
        question="Hi",
        conversation_id=conv,
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=thread,
        user_id=USER,
    )
    assert turn1["final_answer"] == "Hi! How can I help?"

    turn2 = await run_chat_graph(
        question="Hello again",
        conversation_id=conv,
        history_messages=None,
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=thread,
        user_id=USER,
    )

    assert turn2["final_answer"] == "Sure, glad to continue!"
    turn2_sent_history = fake_general.call_args_list[1].args[0]
    assert [msg.content for msg in turn2_sent_history] == ["Hi", "Hi! How can I help?"]
    assert [msg.content for msg in turn2["messages"]] == [
        "Hi",
        "Hi! How can I help?",
        "Hello again",
        "Sure, glad to continue!",
    ]


async def test_checkpoint_avoids_duplicating_history_when_stateless_client_resends_it():
    saver = InMemorySaver()
    fake_general = AsyncMock(side_effect=["Reply 1", "Reply 2"])
    conv = "conv-angular-1"
    thread = owned(conv)

    await run_chat_graph(
        question="Hi",
        conversation_id=conv,
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=thread,
        user_id=USER,
    )

    resent_history = [HumanMessage(content="Hi"), AIMessage(content="Reply 1")]
    turn2 = await run_chat_graph(
        question="Thanks",
        conversation_id=conv,
        history_messages=resent_history,
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=thread,
        user_id=USER,
    )

    assert [msg.content for msg in turn2["messages"]] == ["Hi", "Reply 1", "Thanks", "Reply 2"]


async def test_checkpoint_isolates_separate_conversation_threads():
    saver = InMemorySaver()
    fake_general = AsyncMock(side_effect=["Answer A1", "Answer B1", "Answer A2"])

    await run_chat_graph(
        "Hi",
        "thread-A",
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=owned("thread-A"),
        user_id=USER,
    )
    await run_chat_graph(
        "Hello",
        "thread-B",
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=owned("thread-B"),
        user_id=USER,
    )
    turn_a2 = await run_chat_graph(
        "Thanks",
        "thread-A",
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=owned("thread-A"),
        user_id=USER,
    )

    assert [msg.content for msg in turn_a2["messages"]] == ["Hi", "Answer A1", "Thanks", "Answer A2"]


async def test_failed_turn_is_rolled_back_so_next_turn_has_no_orphan_question():
    saver = InMemorySaver()
    conv = "conv-rollback-1"
    thread = owned(conv)
    failing_general = AsyncMock(side_effect=OllamaConnectionError("Ollama down"))
    with pytest.raises(OllamaConnectionError):
        await run_chat_graph(
            question="Second question",
            conversation_id=conv,
            general_chat_fn=failing_general,
            checkpointer=saver,
            thread_id=thread,
            user_id=USER,
        )

    saved_after_failure = await get_conversation_checkpoint(
        owned_thread_id=thread, checkpointer=saver
    )
    assert [msg.content for msg in saved_after_failure.get("messages", [])] == []

    working_general = AsyncMock(return_value="Hello!")
    turn2 = await run_chat_graph(
        question="Another question",
        conversation_id=conv,
        general_chat_fn=working_general,
        checkpointer=saver,
        thread_id=thread,
        user_id=USER,
    )
    sent_history = working_general.call_args.args[0]
    assert sent_history == []
    assert [msg.content for msg in turn2["messages"]] == ["Another question", "Hello!"]


# Cell 3: per-turn transient field reset & checkpoint inspection tests


async def test_checkpoint_resets_transient_rag_fields_on_subsequent_general_turn(monkeypatch):
    saver = InMemorySaver()
    conv = "conv-reset-1"
    thread = owned(conv)
    monkeypatch.setattr(
        "app.graph.nodes.retrieve_relevant_chunks",
        AsyncMock(
            return_value=[
                {
                    "content": "Standard shipping takes 3 to 5 business days.",
                    "source": "shipping-faq.md",
                    "source_path": "faq/shipping-faq.md",
                    "document_type": "faq",
                    "chunk_index": 0,
                    "score": 0.85,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        "app.graph.nodes.ask_grounded_question",
        AsyncMock(return_value="Standard shipping takes 3 to 5 business days [1]."),
    )
    fake_general = AsyncMock(return_value="You're welcome!")

    turn1 = await run_chat_graph(
        question="How long does standard shipping take?",
        conversation_id=conv,
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=thread,
        user_id=USER,
    )
    assert len(turn1["retrieved_docs"]) == 1
    assert len(turn1["rag_sources"]) == 1

    turn2 = await run_chat_graph(
        question="Thanks",
        conversation_id=conv,
        general_chat_fn=fake_general,
        checkpointer=saver,
        thread_id=thread,
        user_id=USER,
    )

    assert turn2["route"] == "general"
    assert turn2["retrieved_docs"] == []
    assert turn2["rag_sources"] == []
    assert turn2["combined_context"] == ""
    assert len(turn2["messages"]) == 4


async def test_get_conversation_checkpoint_returns_saved_state_or_empty_dict():
    saver = InMemorySaver()
    assert await get_conversation_checkpoint(owned_thread_id=owned("unknown-id"), checkpointer=saver) == {}

    conv = "conv-inspect"
    thread = owned(conv)
    await run_chat_graph(
        "Hi",
        conv,
        general_chat_fn=AsyncMock(return_value="Hello!"),
        checkpointer=saver,
        thread_id=thread,
        user_id=USER,
    )
    saved = await get_conversation_checkpoint(owned_thread_id=thread, checkpointer=saver)

    assert saved["conversation_id"] == conv
    assert saved["final_answer"] == "Hello!"
    assert len(saved["messages"]) == 2


async def test_get_conversation_checkpoint_rejects_public_conversation_id_alone():
    with pytest.raises(ValueError, match="owned_thread_id"):
        await get_conversation_checkpoint(owned_thread_id="public-only-no-colon")


async def test_run_chat_graph_requires_owned_thread_id():
    with pytest.raises(ValueError, match="Owned thread_id is required"):
        await run_chat_graph(
            question="Hi",
            conversation_id="c1",
            general_chat_fn=AsyncMock(return_value="x"),
            checkpointer=InMemorySaver(),
            user_id=USER,
        )


# Cell 4: FastAPI POST /api/ai/chat multi-turn checkpoint test


def test_fastapi_chat_endpoint_resumes_thread_state_across_requests(client, monkeypatch):
    fake_ask = AsyncMock(side_effect=["Hi! Welcome to our store.", "Happy to help again!"])
    monkeypatch.setattr("app.services.chat_service.ask_langchain", fake_ask)

    res1 = client.post(
        "/api/ai/chat",
        json={"message": "Hi", "conversation_id": "http-thread-1"},
    )
    assert res1.status_code == 200
    assert res1.json()["assistant_message"] == "Hi! Welcome to our store."

    res2 = client.post(
        "/api/ai/chat",
        json={"message": "Thanks", "conversation_id": "http-thread-1"},
    )
    assert res2.status_code == 200
    body2 = res2.json()
    assert set(body2.keys()) == {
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
    assert body2["assistant_message"] == "Happy to help again!"
    assert body2["sources"] == []
    assert body2["found"] is None

    sent_history_turn2 = fake_ask.call_args_list[1].args[0]
    assert [msg.content for msg in sent_history_turn2] == ["Hi", "Hi! Welcome to our store."]
