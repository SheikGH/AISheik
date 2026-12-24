"""
LangGraph tracing behaviour (Phase D).

These tests never upload to LangSmith cloud.
They check that:
  - run_chat_graph passes one root run config (run_name/tags/metadata/thread_id)
  - chatbot behaviour still works when tracing is disabled
  - parent callbacks can be attached onto child configs
  - MCP subgraph accepts nested run config without breaking tool execution
"""

# Cell 1: imports
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langsmith import tracing_context

from app.auth.internal_jwt import AuthenticatedPrincipal
from app.auth.request_context import bind_request_auth, reset_request_auth
from app.graph import mcp_subgraph, workflow
from app.observability import langsmith_setup


# Cell 2: keep process tracing off unless a test opts in
@pytest.fixture(autouse=True)
def restore_langsmith_env(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    yield


# Cell 3: root graph config shape
def test_build_graph_run_config_is_single_chat_root():
    # Step 1: build the root config for one conversation
    run_config = langsmith_setup.build_graph_run_config("conv-graph-1")

    # Step 2: check the single-root naming used by run_chat_graph
    assert run_config["run_name"] == "ecommerce_chat_graph"
    assert run_config["configurable"]["thread_id"] == "conv-graph-1"
    assert "langgraph" in run_config["tags"]
    assert "chat" in run_config["tags"]
    assert run_config["metadata"]["conversation_id"] == "conv-graph-1"
    assert "api_key" not in run_config["metadata"]


# Cell 4a: extract_parent_trace_config keeps only safe tracing fields
def test_extract_parent_trace_config_drops_runtime_noise():
    # Step 1: pretend LangGraph injected a bulky config
    bulky = {
        "callbacks": ["graph-callback"],
        "metadata": {
            "conversation_id": "c-1",
            "service": "ai-service",
            "langgraph_node": "mcp_tool_execution",
        },
        "configurable": {"thread_id": "c-1", "__pregel_task_id": "should-not-copy"},
    }

    # Step 2: extract
    parent = langsmith_setup.extract_parent_trace_config(bulky)

    # Step 3: only callbacks + safe metadata remain
    assert parent["callbacks"] == ["graph-callback"]
    assert parent["metadata"] == {
        "conversation_id": "c-1",
        "service": "ai-service",
    }
    assert "configurable" not in parent


# Cell 4b: attach_parent_callbacks copies callbacks and fills missing metadata
def test_attach_parent_callbacks_merges_safely():
    # Step 1: parent graph config and child LangChain config
    parent = {
        "callbacks": ["parent-callback-marker"],
        "metadata": {"conversation_id": "parent-1", "service": "ai-service"},
    }
    child = {
        "run_name": "langchain_general_chat",
        "metadata": {"conversation_id": "child-keeps-this", "extra": "x"},
        "tags": ["langchain"],
    }

    # Step 2: merge
    merged = langsmith_setup.attach_parent_callbacks(child, parent)

    # Step 3: callbacks come from parent; child conversation_id is preserved
    assert merged["callbacks"] == ["parent-callback-marker"]
    assert merged["metadata"]["conversation_id"] == "child-keeps-this"
    assert merged["metadata"]["service"] == "ai-service"
    assert merged["metadata"]["extra"] == "x"
    assert child.get("callbacks") is None


# Cell 5: run_chat_graph passes the LangGraph root config into ainvoke
async def test_run_chat_graph_passes_root_langsmith_config(monkeypatch):
    # Step 1: fake compiled graph that records the config
    recorded = {}

    class FakeGraph:
        async def aget_state(self, config):
            recorded["aget_state_config"] = config
            return SimpleNamespace(values={})

        async def ainvoke(self, state, config=None):
            recorded["ainvoke_config"] = config
            return {
                **state,
                "route": "general",
                "final_answer": "Hello from fake graph",
            }

        async def aupdate_state(self, config, values):
            recorded["aupdate_config"] = config

    monkeypatch.setattr(workflow, "build_chat_graph", lambda **kwargs: FakeGraph())

    # Step 2: run one turn with server-owned thread_id
    user_id = "user-root-9"
    conversation_id = "conv-root-9"
    owned_thread = f"{user_id}:{conversation_id}"
    result = await workflow.run_chat_graph(
        question="Hi",
        conversation_id=conversation_id,
        history_messages=[],
        thread_id=owned_thread,
        user_id=user_id,
    )

    # Step 3: one root config with owned checkpoint thread_id + LangSmith naming
    assert result["final_answer"] == "Hello from fake graph"
    invoke_config = recorded["ainvoke_config"]
    assert invoke_config["run_name"] == "ecommerce_chat_graph"
    assert invoke_config["configurable"]["thread_id"] == owned_thread
    assert "langgraph" in invoke_config["tags"]
    assert invoke_config["metadata"]["conversation_id"] == conversation_id
    assert recorded["aget_state_config"]["configurable"]["thread_id"] == owned_thread


# Cell 6: graph still works when LangSmith tracing is disabled
async def test_run_chat_graph_works_when_tracing_disabled(monkeypatch):
    # Step 1: force tracing helpers off
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_TRACING", False)
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_API_KEY", "")
    assert langsmith_setup.configure_langsmith() is False

    # Step 2: fake general chat answer through the real graph
    async def fake_ask(history, question):
        return f"Echo: {question}"

    from langgraph.checkpoint.memory import InMemorySaver

    with tracing_context(enabled=False):
        result = await workflow.run_chat_graph(
            question="Hello there",
            conversation_id="conv-disabled-1",
            history_messages=[],
            general_chat_fn=fake_ask,
            checkpointer=InMemorySaver(),
            thread_id="user-disabled:conv-disabled-1",
            user_id="user-disabled",
        )

    # Step 3: chatbot behaviour unchanged
    assert result["route"] == "general"
    assert result["final_answer"] == "Echo: Hello there"


# Cell 7: MCP subgraph ainvoke receives nested run config
async def test_mcp_subgraph_receives_nested_run_config(monkeypatch):
    # Step 1: record subgraph ainvoke config
    recorded = {}

    class FakeSubgraph:
        async def ainvoke(self, state, config=None):
            recorded["config"] = config
            return {"messages": state["messages"] + [AIMessage(content="Found one laptop.")]}

    def fake_build(model, tools, collected_results, **kwargs):
        # Successful catalog tool evidence so Unit 2B groundedness keeps the answer
        collected_results.append(
            {
                "tool": "search_products",
                "ok": True,
                "raw_text": '{"products":[{"name":"Laptop"}]}',
            }
        )
        return FakeSubgraph()

    monkeypatch.setattr(mcp_subgraph, "build_mcp_tool_subgraph", fake_build)

    # Step 2: run subgraph with parent callbacks
    parent = {"callbacks": ["graph-callback"], "metadata": {"conversation_id": "conv-mcp-1"}}
    result = await mcp_subgraph.run_mcp_tool_subgraph(
        model=object(),
        tools=[],
        history=[],
        question="Do you sell laptops?",
        conversation_id="conv-mcp-1",
        parent_config=parent,
    )

    # Step 3: nested MCP config is present and inherits parent callbacks
    assert result["answer"] == "Found one laptop."
    assert recorded["config"]["run_name"] == "langgraph_mcp_subgraph"
    assert recorded["config"]["callbacks"] == ["graph-callback"]
    assert recorded["config"]["metadata"]["conversation_id"] == "conv-mcp-1"
    assert "mcp" in recorded["config"]["tags"]


# Cell 8: missing API key does not break graph config construction
def test_graph_config_available_with_missing_api_key(monkeypatch):
    # Step 1: tracing requested without a key
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_API_KEY", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_PROJECT", "ECommerceAI-Development")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_ENDPOINT", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_WORKSPACE_ID", "")

    # Step 2: configure safely disables tracing; config builders still work
    assert langsmith_setup.configure_langsmith() is False
    run_config = langsmith_setup.build_graph_run_config("conv-no-key")
    assert run_config["run_name"] == "ecommerce_chat_graph"
    assert run_config["configurable"]["thread_id"] == "conv-no-key"


def _bind_correlation(correlation_id: str, user_id: str):
    principal = AuthenticatedPrincipal(
        subject=user_id,
        user_id=user_id,
        email=None,
        roles=("User",),
        correlation_id=correlation_id,
        is_service=False,
    )
    return bind_request_auth(None, principal)


class _RecordingGraph:
    def __init__(self, recorded: dict, snapshot):
        self._recorded = recorded
        self._snapshot = snapshot

    async def aget_state(self, config):
        self._recorded["aget_state_config"] = config
        return self._snapshot

    async def ainvoke(self, state, config=None):
        self._recorded["ainvoke_config"] = config
        if isinstance(state, dict):
            return {**state, "route": "general", "final_answer": "Hello from fake graph"}
        return {"final_answer": "Approval recorded", "approval": {"status": "approved"}}


# Cell 9: the API correlation id is copied onto the LangGraph root metadata
async def test_run_chat_graph_metadata_includes_existing_correlation_id(monkeypatch):
    recorded: dict = {}
    monkeypatch.setattr(
        workflow,
        "build_chat_graph",
        lambda **kwargs: _RecordingGraph(recorded, SimpleNamespace(values={})),
    )
    user_id = "user-corr-1"
    conversation_id = "conv-corr-1"
    question = "Where is private order 88421?"
    tokens = _bind_correlation("corr-from-api", user_id)
    try:
        await workflow.run_chat_graph(
            question=question,
            conversation_id=conversation_id,
            history_messages=[],
            thread_id=f"{user_id}:{conversation_id}",
            user_id=user_id,
        )
    finally:
        reset_request_auth(tokens)

    metadata = recorded["ainvoke_config"]["metadata"]
    assert metadata["correlation_id"] == "corr-from-api"
    assert metadata["user_id"] == user_id
    assert metadata["conversation_id"] == conversation_id
    assert question not in str(metadata)
    assert "authorization" not in metadata
    assert "token" not in metadata
    assert "api_key" not in metadata


# Cell 10: approval resume uses the same bound correlation id
async def test_resume_approval_graph_metadata_includes_existing_correlation_id(monkeypatch):
    recorded: dict = {}
    user_id = "user-corr-2"
    conversation_id = "conv-corr-2"
    snapshot = SimpleNamespace(
        values={
            "user_id": user_id,
            "conversation_id": conversation_id,
            "messages": ["kept"],
            "approval": {"approval_id": "ap-1", "status": "pending", "consumed": False},
        },
        next=("human_approval",),
    )
    monkeypatch.setattr(
        workflow,
        "build_chat_graph",
        lambda **kwargs: _RecordingGraph(recorded, snapshot),
    )
    tokens = _bind_correlation("corr-resume-1", user_id)
    try:
        await workflow.resume_approval_graph(
            conversation_id=conversation_id,
            user_id=user_id,
            thread_id=f"{user_id}:{conversation_id}",
            approved=True,
            approval_id="ap-1",
        )
    finally:
        reset_request_auth(tokens)

    metadata = recorded["ainvoke_config"]["metadata"]
    assert metadata["correlation_id"] == "corr-resume-1"
    assert "Bearer" not in str(metadata)


# Cell 11: child spans keep the correlation id and drop prompt-like fields
def test_parent_trace_keeps_correlation_id_and_drops_sensitive_fields():
    parent = langsmith_setup.extract_parent_trace_config(
        {
            "metadata": {
                "conversation_id": "c-1",
                "correlation_id": "corr-child-1",
                "user_id": "user-1",
                "service": "ai-service",
                "message": "Where is private order 88421?",
                "authorization": "Bearer secret-token",
            }
        }
    )
    metadata = parent["metadata"]
    assert metadata["correlation_id"] == "corr-child-1"
    assert "message" not in metadata
    assert "authorization" not in metadata
    assert "88421" not in str(metadata)
    assert "secret-token" not in str(metadata)
