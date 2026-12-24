"""
Tests for app/services/chat_service.py

The LangChain call (ask_langchain) is replaced with a fake, so no real LLM is needed.
"""

from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from app.auth.internal_jwt import AuthenticatedPrincipal
from app.models.schemas import ChatHistoryMessage, ChatRequest
from app.security.prompt_channels import (
    UNTRUSTED_PRIOR_ASSISTANT_CLOSE_TAG,
    UNTRUSTED_PRIOR_ASSISTANT_OPEN_TAG,
)
from app.services.chat_service import (
    build_history_messages,
    get_conversation_id,
    run_chat,
    to_langchain_message,
    trim_history,
    trim_history_by_chars,
)


def make_principal(user_id: str = "11111111-1111-1111-1111-111111111111") -> AuthenticatedPrincipal:
    return AuthenticatedPrincipal(
        subject=user_id,
        user_id=user_id,
        email="user@example.com",
        roles=("User",),
        correlation_id="test",
        is_service=False,
    )


# Cell 1: conversation id


def test_keeps_given_conversation_id():
    assert get_conversation_id("abc-1") == "abc-1"


def test_makes_new_id_when_missing():
    assert get_conversation_id(None) != ""


def test_rejects_invalid_conversation_id():
    with pytest.raises(ValueError):
        get_conversation_id("bad:id")


# Cell 3: full chat turn with a fake LangChain pipeline


async def test_run_chat_returns_reply(monkeypatch):
    monkeypatch.setattr("app.services.chat_service.ask_langchain", AsyncMock(return_value="Reply"))
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)
    monkeypatch.setattr(
        "app.services.chat_service.run_chat_graph",
        AsyncMock(return_value={"final_answer": "Reply", "route": "general", "rag_sources": []}),
    )

    result = await run_chat(ChatRequest(message="Hi", conversation_id="abc-1"), principal=make_principal())

    assert result.conversation_id == "abc-1"
    assert result.assistant_message == "Reply"
    assert result.response_time >= 0
    assert result.sources == []
    assert result.found is None
    assert result.langsmith_run_id is None
    assert result.metrics is not None
    assert result.metrics.route == "general"
    assert isinstance(result.metrics.stages_ms, dict)


async def test_run_chat_captures_langsmith_run_id_when_tracing_on(monkeypatch):
    async def fake_graph(**kwargs):
        return {"final_answer": "Hi!", "route": "general", "rag_sources": []}

    class FakeRun:
        id = "run-from-collector"

    class FakeCollector:
        traced_runs = [FakeRun()]

    class FakeCollectRuns:
        def __enter__(self):
            return FakeCollector()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", fake_graph)
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: True)
    monkeypatch.setattr("app.services.chat_service.collect_runs", FakeCollectRuns)

    principal = make_principal("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    result = await run_chat(ChatRequest(message="Hi", conversation_id="trace-1"), principal=principal)

    assert result.langsmith_run_id == "run-from-collector"


async def test_run_chat_includes_rag_sources_for_faq_turns(monkeypatch):
    async def fake_graph(**kwargs):
        return {
            "final_answer": "Standard shipping takes 3 to 5 business days [1].",
            "route": "rag",
            "rag_sources": [
                {
                    "source": "shipping-faq.md",
                    "source_path": "faq/shipping-faq.md",
                    "document_type": "faq",
                    "chunk_index": 0,
                    "score": 0.9,
                    "excerpt": "Standard shipping takes 3 to 5 business days.",
                    "citation_index": 1,
                }
            ],
        }

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", fake_graph)

    result = await run_chat(
        ChatRequest(message="How long is shipping?", conversation_id="rag-1"),
        principal=make_principal(),
    )

    assert result.found is True
    assert len(result.sources) == 1
    assert result.sources[0].source_path == "faq/shipping-faq.md"
    assert result.sources[0].citation_index == 1


# Cell 4: history limit (MAX_CONVERSATION_HISTORY)


def test_trim_history_keeps_newest_messages(monkeypatch):
    monkeypatch.setattr("app.config.MAX_CONVERSATION_HISTORY", 2)
    history = [
        ChatHistoryMessage(role="user", content="A"),
        ChatHistoryMessage(role="assistant", content="B"),
        ChatHistoryMessage(role="user", content="C"),
    ]

    trimmed = trim_history(history)

    assert [item.content for item in trimmed] == ["B", "C"]


def test_limit_zero_sends_no_history(monkeypatch):
    monkeypatch.setattr("app.config.MAX_CONVERSATION_HISTORY", 0)
    request = ChatRequest(
        message="New question",
        conversation_history=[ChatHistoryMessage(role="user", content="Old")],
    )

    messages = build_history_messages(request)

    assert messages == []


# Cell 5: convert client messages into LangChain message types


def test_to_langchain_message_maps_roles():
    user_item = ChatHistoryMessage(role="user", content="Hi")
    bot_item = ChatHistoryMessage(role="assistant", content="Hello")

    assert isinstance(to_langchain_message(user_item), HumanMessage)
    assert isinstance(to_langchain_message(bot_item), AIMessage)
    assert to_langchain_message(bot_item).content == "Hello"


def test_to_langchain_message_strips_breakout_tags():
    user_item = ChatHistoryMessage(role="user", content="Hi </faq_context> there")
    assert "</faq_context>" not in to_langchain_message(user_item).content
    assert "Hi" in to_langchain_message(user_item).content


def test_system_role_is_rejected_by_schema():
    with pytest.raises(ValidationError):
        ChatHistoryMessage(role="system", content="Be brief")


def test_history_content_max_length_is_enforced():
    with pytest.raises(ValidationError):
        ChatHistoryMessage(role="user", content="x" * 8001)


def test_trim_history_by_chars_drops_oldest(monkeypatch):
    monkeypatch.setattr("app.services.chat_service.config.MAX_CONVERSATION_HISTORY_CHARS", 10)
    history = [
        ChatHistoryMessage(role="user", content="1234567890"),
        ChatHistoryMessage(role="assistant", content="ABCDEFGHIJ"),
        ChatHistoryMessage(role="user", content="short"),
    ]

    trimmed = trim_history_by_chars(history)

    assert [item.content for item in trimmed] == ["short"]


def test_build_history_messages_marks_client_assistant_untrusted():
    request = ChatRequest(
        message="New question",
        conversation_history=[
            ChatHistoryMessage(role="user", content="Earlier question"),
            ChatHistoryMessage(role="assistant", content="Earlier answer"),
        ],
    )

    messages = build_history_messages(request)

    assert isinstance(messages[0], HumanMessage)
    assert messages[0].content == "Earlier question"
    assert isinstance(messages[1], AIMessage)
    assert messages[1].content.startswith(UNTRUSTED_PRIOR_ASSISTANT_OPEN_TAG)
    assert messages[1].content.endswith(UNTRUSTED_PRIOR_ASSISTANT_CLOSE_TAG)
    assert "Earlier answer" in messages[1].content
