"""
LangChain tracing behaviour (Phase C).

These tests never upload to LangSmith cloud.
They check that:
  - chain ainvoke receives a run config
  - collect_runs sees named/tagged child LLM spans when local tracing is collected
  - chatbot helpers still work when LangSmith tracing is disabled
"""

# Cell 1: imports
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tracers.context import collect_runs
from langsmith import tracing_context

from app.observability import langsmith_setup
from app.services import langchain_service, rag_chain


# Cell 2: restore LangSmith env after tests that touch configure_langsmith
@pytest.fixture(autouse=True)
def restore_langsmith_env(monkeypatch):
    # Step 1: force tracing off in the process for this module unless a test opts in
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    yield


# Cell 3: general chat chain is named and tagged for LangSmith
async def test_general_chat_collects_named_langchain_trace(monkeypatch):
    # Step 1: replace Ollama with a fake chat model
    fake_model = FakeListChatModel(responses=["Hello from fake model"])
    monkeypatch.setattr(langchain_service, "create_chat_model", lambda: fake_model)

    # Step 2: collect local runs (no cloud upload required)
    with tracing_context(enabled=False):
        with collect_runs() as collector:
            answer = await langchain_service.ask_langchain(
                [],
                "Hi",
                conversation_id="trace-general-1",
            )

    # Step 3: answer is unchanged; root run uses our run_name and conversation metadata
    assert answer == "Hello from fake model"
    assert len(collector.traced_runs) == 1
    root = collector.traced_runs[0]
    assert root.name == "langchain_general_chat"
    assert "langchain" in (root.tags or [])
    assert root.metadata.get("conversation_id") == "trace-general-1"
    child_types = {child.run_type for child in (root.child_runs or [])}
    assert "llm" in child_types
    assert "prompt" in child_types


# Cell 4: RAG grounded chain is named and tagged for LangSmith
async def test_rag_answer_collects_named_langchain_trace(monkeypatch):
    # Step 1: fake model for the grounded RAG chain
    fake_model = FakeListChatModel(responses=["Standard shipping takes 3 to 5 business days."])
    monkeypatch.setattr(rag_chain, "create_rag_model", lambda: fake_model)

    # Step 2: one fake FAQ match
    matches = [
        {
            "content": "Standard shipping takes 3 to 5 business days.",
            "source": "shipping-faq.md",
            "source_path": "faq/shipping-faq.md",
            "document_type": "faq",
            "chunk_index": 0,
            "score": 0.9,
        }
    ]

    # Step 3: collect the local trace
    with tracing_context(enabled=False):
        with collect_runs() as collector:
            answer = await rag_chain.ask_grounded_question(
                "How long is shipping?",
                matches,
                conversation_id="trace-rag-1",
            )

    # Step 4: check naming and metadata (including chunk count)
    assert "shipping" in answer.lower()
    root = collector.traced_runs[0]
    assert root.name == "langchain_rag_answer"
    assert "rag" in (root.tags or [])
    assert root.metadata.get("conversation_id") == "trace-rag-1"
    assert root.metadata.get("retrieved_chunk_count") == 1


# Cell 5: ask_langchain still works when tracing is explicitly disabled
async def test_general_chat_works_when_tracing_disabled(monkeypatch):
    # Step 1: configure helpers as disabled
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_TRACING", False)
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_API_KEY", "")
    assert langsmith_setup.configure_langsmith() is False

    # Step 2: fake model answer
    fake_model = FakeListChatModel(responses=["Still works"])
    monkeypatch.setattr(langchain_service, "create_chat_model", lambda: fake_model)

    # Step 3: call with tracing_context forced off
    with tracing_context(enabled=False):
        answer = await langchain_service.ask_langchain([], "Hello")

    # Step 4: chatbot behaviour is unchanged
    assert answer == "Still works"


# Cell 6: missing API key must not break chain invocation
async def test_chain_invocation_survives_missing_api_key(monkeypatch):
    # Step 1: operator asked for tracing but forgot the key
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_API_KEY", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_PROJECT", "ECommerceAI-Development")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_ENDPOINT", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_WORKSPACE_ID", "")
    assert langsmith_setup.configure_langsmith() is False

    # Step 2: fake chain proves ainvoke still receives config and returns an AIMessage
    fake_chain = MagicMock()
    fake_chain.ainvoke = AsyncMock(return_value=AIMessage(content="OK without LangSmith"))
    monkeypatch.setattr(langchain_service, "build_chat_chain", lambda: fake_chain)

    # Step 3: ask a question
    answer = await langchain_service.ask_langchain([], "Hi", conversation_id="no-key")

    # Step 4: answer returns; config was still attached for when tracing is later enabled
    assert answer == "OK without LangSmith"
    invoke_config = fake_chain.ainvoke.call_args.kwargs["config"]
    assert invoke_config["run_name"] == "langchain_general_chat"
    assert invoke_config["configurable"]["thread_id"] == "no-key"


# Cell 7: build_langchain_config adds the langchain tag and safe metadata
def test_build_langchain_config_shape():
    # Step 1: build a config for a router-style call
    run_config = langsmith_setup.build_langchain_config(
        run_name="langchain_route_classifier",
        conversation_id="c-9",
        tags=["router"],
        extra_metadata={"api_key": "should-not-appear", "router_model": "qwen2.5:7b"},
    )

    # Step 2: check tags, names, and redaction
    assert run_config["run_name"] == "langchain_route_classifier"
    assert run_config["configurable"]["thread_id"] == "c-9"
    assert "langchain" in run_config["tags"]
    assert "router" in run_config["tags"]
    assert run_config["metadata"]["router_model"] == "qwen2.5:7b"
    assert "api_key" not in run_config["metadata"]
