"""
Unit tests for hybrid routing and combined RAG + MCP execution in LangGraph (Phase E).

Covers:
  1) Fast rule routing skips the LLM router for greetings and clear keyword questions
  2) Structured-output LLM router fallback classifies ambiguous multi-word questions
     into "rag", "mcp", or "mixed" (with focused sub-queries)
  3) Safe fallback to "general" when the LLM router errors or LANGGRAPH_LLM_ROUTING=False
  4) Full mixed StateGraph execution: understand -> route -> rag_retrieval -> mcp_tool_execution
     -> combine_results -> generate_final_answer -> END
  5) Partial failures on mixed questions: MCP down, ChromaDB down, RAG not found, both down, MCP disabled
"""

# Cell 1: imports and reusable test helpers
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage

from app import config
from app.graph.nodes import route_question_node, understand_question_node
from app.graph.state import RouteDecision, build_initial_turn_state
from tests.graph_helpers import run_owned_chat_graph as run_chat_graph
from app.graph.question_rules import MCP_UNAVAILABLE_REPLY, RAG_UNAVAILABLE_REPLY
from app.services.exceptions import McpUnavailableError, VectorStoreError
from app.services.rag_chain import NOT_FOUND_ANSWER


def sample_return_match() -> dict:
    return {
        "content": "Open My Orders to submit a return request within 30 days.",
        "source": "returns-faq.md",
        "source_path": "faq/returns-faq.md",
        "document_type": "faq",
        "chunk_index": 0,
        "score": 0.88,
    }


def sample_mcp_laptop_result() -> dict:
    return {
        "answer": "We have Laptop in stock (7 available) for $2,500.00.",
        "tools_used": ["search_products"],
        "mcp_results": [
            {
                "tool": "search_products",
                "ok": True,
                "content": '<tool_data tool="search_products">\n{"products": [{"name": "Laptop", "price": 2500}]}\n</tool_data>',
                "raw_text": '{"products": [{"name": "Laptop", "price": 2500}]}',
            }
        ],
    }


def make_fake_structured_router(decision: RouteDecision | None = None, *, fail_with: Exception | None = None):
    """Build a minimal fake ChatOllama supporting with_structured_output(RouteDecision)."""
    calls = []

    class FakeStructuredModel:
        async def ainvoke(self, messages, config=None):
            # config is the optional LangSmith/LangChain run config (Phase C)
            calls.append(messages)
            if fail_with is not None:
                raise fail_with
            return decision

    class FakeRouterModel:
        def with_structured_output(self, schema):
            assert schema is RouteDecision
            return FakeStructuredModel()

    return FakeRouterModel(), calls


# Cell 2: hybrid router tests (fast rules vs structured LLM fallback)


async def test_hybrid_router_skips_llm_for_greetings_and_clear_keyword_questions(monkeypatch):
    # Step 1: guard LLM router from being called
    fake_llm = AsyncMock(side_effect=AssertionError("LLM router should not run for obvious inputs"))
    monkeypatch.setattr("app.graph.nodes.classify_question_with_llm", fake_llm)

    # Step 2: test greeting, clear RAG, clear MCP, and clear Mixed
    for question, expected in [
        ("Hello!", "general"),
        ("What is the return policy?", "rag"),
        ("What laptops are available?", "mcp"),
        ("Show me available laptops and explain the return policy.", "mixed"),
    ]:
        state = build_initial_turn_state("conv-fast", question)
        state.update(understand_question_node(state))
        update = await route_question_node(state)

        # Step 3: exact expected route without calling LLM
        assert update["route"] == expected


async def test_hybrid_router_uses_structured_llm_for_ambiguous_mixed_question(monkeypatch):
    # Step 1: ambiguous phrasing without explicit regex keywords
    question = "Can I buy something portable for work and send it back if it arrives broken?"
    fake_model, calls = make_fake_structured_router(
        RouteDecision(
            route="mixed",
            reason="Customer asks both for portable work items and sending back broken items.",
            mcp_query="portable work items",
            rag_query="send back broken items",
        )
    )
    monkeypatch.setattr("app.graph.nodes.create_router_model", lambda: fake_model)

    state = build_initial_turn_state("conv-ambig-mixed", question)
    state.update(understand_question_node(state))

    # Step 2: run Node 2
    update = await route_question_node(state)

    # Step 3: structured LLM decision and focused sub-queries are applied
    assert len(calls) == 1
    assert update["route"] == "mixed"
    assert update["mcp_query"] == "portable work items"
    assert update["rag_query"] == "send back broken items"
    assert "portable work items" in update["route_reason"]


async def test_hybrid_router_uses_structured_llm_for_ambiguous_rag_and_mcp_questions(monkeypatch):
    # Step 1: ambiguous policy question
    fake_rag_model, _ = make_fake_structured_router(
        RouteDecision(route="rag", reason="Asking about getting money back.")
    )
    monkeypatch.setattr("app.graph.nodes.create_router_model", lambda: fake_rag_model)

    state = build_initial_turn_state("conv-ambig-rag", "How do I get my money back if something is broken?")
    state.update(understand_question_node(state))
    rag_update = await route_question_node(state)
    assert rag_update["route"] == "rag"

    # Step 2: ambiguous live catalog question
    fake_mcp_model, _ = make_fake_structured_router(
        RouteDecision(route="mcp", reason="Asking what gadgets are sold right now.")
    )
    monkeypatch.setattr("app.graph.nodes.create_router_model", lambda: fake_mcp_model)

    state2 = build_initial_turn_state("conv-ambig-mcp", "What cool gadgets do you sell right now?")
    state2.update(understand_question_node(state2))
    mcp_update = await route_question_node(state2)
    assert mcp_update["route"] == "mcp"


async def test_hybrid_router_falls_back_to_general_when_llm_router_fails(monkeypatch):
    # Step 1: simulate structured output failure from a local model
    fake_model, _ = make_fake_structured_router(fail_with=ValueError("bad json"))
    monkeypatch.setattr("app.graph.nodes.create_router_model", lambda: fake_model)

    state = build_initial_turn_state("conv-router-fail", "Could you tell me more about your store experience?")
    state.update(understand_question_node(state))

    # Step 2: run Node 2
    update = await route_question_node(state)

    # Step 3: safely falls back to "general" without crashing
    assert update["route"] == "general"
    assert "defaulted to 'general'" in update["route_reason"]


async def test_hybrid_router_skips_llm_when_disabled_in_config(monkeypatch):
    # Step 1: disable LLM routing
    monkeypatch.setattr(config, "LANGGRAPH_LLM_ROUTING", False)
    monkeypatch.setattr(
        "app.graph.nodes.classify_question_with_llm",
        AsyncMock(side_effect=AssertionError("LLM router must not run when disabled")),
    )

    state = build_initial_turn_state("conv-disabled", "Can I buy something portable for work today?")
    state.update(understand_question_node(state))

    # Step 2 & 3: stays "general" immediately
    update = await route_question_node(state)
    assert update["route"] == "general"


# Cell 3: full mixed StateGraph execution tests (happy path + partial failures)


async def test_chat_graph_combines_rag_and_mcp_for_mixed_question(monkeypatch):
    # Step 1: mock RAG retrieval, RAG grounded answer, and MCP ToolNode subgraph
    fake_retrieve = AsyncMock(return_value=[sample_return_match()])
    fake_grounded = AsyncMock(
        return_value="You can submit a return request via My Orders within 30 days [1]."
    )
    fake_mcp = AsyncMock(return_value=sample_mcp_laptop_result())
    fake_general = AsyncMock(side_effect=AssertionError("General chat must not run for mixed question"))

    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", fake_retrieve)
    monkeypatch.setattr("app.graph.nodes.ask_grounded_question", fake_grounded)
    monkeypatch.setattr("app.graph.nodes.ask_mcp_via_graph", fake_mcp)

    # Step 2: execute the full StateGraph on a mixed customer question
    result = await run_chat_graph(
        question="Show me available laptops and explain the return policy.",
        conversation_id="conv-mixed-ok",
        general_chat_fn=fake_general,
    )

    # Step 3: verify both focused sub-queries ran, combined_context has both sources, and answer merges both
    assert result["route"] == "mixed"
    fake_retrieve.assert_awaited_once_with("explain the return policy")
    assert fake_mcp.await_count == 1
    mcp_args, mcp_kwargs = fake_mcp.await_args
    assert mcp_args == ([], "Show me available laptops")
    assert mcp_kwargs["conversation_id"] == "conv-mixed-ok"
    assert mcp_kwargs["parent_config"] is not None
    assert mcp_kwargs["parent_config"]["metadata"]["conversation_id"] == "conv-mixed-ok"
    assert "callbacks" in mcp_kwargs["parent_config"]
    assert result["tools_used"] == ["search_products"]
    assert len(result["rag_sources"]) == 1
    assert result["rag_sources"][0]["citation_index"] == 1
    assert "<faq_context>" in result["combined_context"]
    assert '<tool_data tool="search_products">' in result["combined_context"]
    assert "Store Catalog:" in result["final_answer"]
    assert "Laptop" in result["final_answer"]
    assert "Store Policy & FAQ:" in result["final_answer"]
    assert "30 days" in result["final_answer"]
    assert isinstance(result["messages"][-1], AIMessage)


async def test_chat_graph_mixed_still_returns_rag_when_mcp_is_down(monkeypatch):
    # Step 1: RAG succeeds, MCP server is unavailable
    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", AsyncMock(return_value=[sample_return_match()]))
    monkeypatch.setattr(
        "app.graph.nodes.ask_grounded_question",
        AsyncMock(return_value="Open My Orders to submit a return request [1]."),
    )
    monkeypatch.setattr(
        "app.graph.nodes.ask_mcp_via_graph",
        AsyncMock(side_effect=McpUnavailableError("mcp-server crashed")),
    )

    # Step 2: run the full StateGraph
    result = await run_chat_graph(
        question="Show me available laptops and explain the return policy.",
        conversation_id="conv-mixed-mcp-down",
        general_chat_fn=AsyncMock(),
    )

    # Step 3: safe MCP fallback + real grounded RAG answer + verified rag_sources
    assert result["route"] == "mixed"
    assert result["mcp_error"] == MCP_UNAVAILABLE_REPLY
    assert MCP_UNAVAILABLE_REPLY in result["final_answer"]
    assert "Open My Orders" in result["final_answer"]
    assert len(result["rag_sources"]) == 1


async def test_chat_graph_mixed_still_returns_mcp_when_chromadb_is_down(monkeypatch):
    # Step 1: ChromaDB fails, MCP succeeds
    monkeypatch.setattr(
        "app.graph.nodes.retrieve_relevant_chunks",
        AsyncMock(side_effect=VectorStoreError("chroma locked")),
    )
    monkeypatch.setattr("app.graph.nodes.ask_mcp_via_graph", AsyncMock(return_value=sample_mcp_laptop_result()))

    # Step 2: run the full StateGraph
    result = await run_chat_graph(
        question="Show me available laptops and explain the return policy.",
        conversation_id="conv-mixed-rag-down",
        general_chat_fn=AsyncMock(),
    )

    # Step 3: real live catalog data + safe RAG fallback + empty rag_sources
    assert result["route"] == "mixed"
    assert result["rag_error"] == RAG_UNAVAILABLE_REPLY
    assert "Laptop" in result["final_answer"]
    assert RAG_UNAVAILABLE_REPLY in result["final_answer"]
    assert result["rag_sources"] == []


async def test_chat_graph_mixed_does_not_invent_policy_when_rag_finds_nothing(monkeypatch):
    # Step 1: MCP succeeds, RAG returns zero matching docs (RAG LLM must NOT be called)
    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        "app.graph.nodes.ask_grounded_question",
        AsyncMock(side_effect=AssertionError("RAG LLM must not be called when no docs match")),
    )
    monkeypatch.setattr("app.graph.nodes.ask_mcp_via_graph", AsyncMock(return_value=sample_mcp_laptop_result()))

    # Step 2: run the full StateGraph
    result = await run_chat_graph(
        question="Show me available laptops and explain your drone delivery warranty.",
        conversation_id="conv-mixed-rag-empty",
        general_chat_fn=AsyncMock(),
    )

    # Step 3: real live catalog data + honest NOT_FOUND_ANSWER on policy side
    assert result["route"] == "mixed"
    assert "Laptop" in result["final_answer"]
    assert NOT_FOUND_ANSWER in result["final_answer"]
    assert result["rag_sources"] == []


async def test_chat_graph_mixed_handles_mcp_disabled_gracefully(monkeypatch):
    # Step 1: MCP disabled in config; RAG still works
    monkeypatch.setattr(config, "MCP_ENABLED", False)
    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", AsyncMock(return_value=[sample_return_match()]))
    monkeypatch.setattr(
        "app.graph.nodes.ask_grounded_question",
        AsyncMock(return_value="Open My Orders to submit a return request [1]."),
    )
    fake_general = AsyncMock(return_value="Live catalog lookup is currently disabled.")

    # Step 2: run the full StateGraph
    result = await run_chat_graph(
        question="Show me available laptops and explain the return policy.",
        conversation_id="conv-mixed-mcp-off",
        general_chat_fn=fake_general,
    )

    # Step 3: catalog half uses general fallback, policy half returns grounded FAQ answer
    assert result["route"] == "mixed"
    assert "Live catalog lookup is currently disabled." in result["final_answer"]
    assert "Open My Orders" in result["final_answer"]
