"""
Unit tests for the basic LangGraph workflow (Phase B).

Covers:
  1) Initial turn state creation and per-turn transient field resets
  2) Node 1 (understand_question_node)
  3) Node 2 (route_question_node) and conditional edge selector (select_route_edge)
  4) Node 5 (combine_results_node) with empty, RAG, MCP, and error inputs
  5) Full StateGraph compilation and execution with mocked LLM + error propagation
"""

# Cell 1: imports
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage, HumanMessage
import pytest

from app import config
from app.graph.nodes import (
    combine_results_node,
    extract_history_for_turn,
    route_question_node,
    select_route_edge,
    understand_question_node,
)
from app.graph.state import build_initial_turn_state
from tests.graph_helpers import run_owned_chat_graph as run_chat_graph
from app.services.exceptions import OllamaConnectionError


# Cell 2: state initialization and history trimming tests


def test_build_initial_turn_state_resets_transient_fields_and_appends_human_message():
    # Step 1: fake prior history and a new question
    history = [
        HumanMessage(content="Earlier question"),
        AIMessage(content="Earlier answer"),
    ]

    # Step 2: build initial state for the new turn
    state = build_initial_turn_state(
        conversation_id="conv-1",
        question="Hi there!",
        history_messages=history,
    )

    # Step 3: verify messages order and clean transient fields
    assert state["conversation_id"] == "conv-1"
    assert state["user_question"] == "Hi there!"
    assert len(state["messages"]) == 3
    assert isinstance(state["messages"][-1], HumanMessage)
    assert state["messages"][-1].content == "Hi there!"
    assert state["retrieved_docs"] == []
    assert state["rag_sources"] == []
    assert state["mcp_results"] == []
    assert state["tools_used"] == []
    assert state["combined_context"] == ""
    assert state["final_answer"] == ""
    assert state["rag_error"] is None
    assert state["mcp_error"] is None
    assert state["error"] is None


def test_extract_history_for_turn_excludes_current_question_and_respects_limit(monkeypatch):
    # Step 1: cap history to 2 messages
    monkeypatch.setattr(config, "MAX_CONVERSATION_HISTORY", 2)
    messages = [
        HumanMessage(content="Q1"),
        AIMessage(content="A1"),
        HumanMessage(content="Q2"),
        AIMessage(content="A2"),
        HumanMessage(content="Current Q3"),
    ]

    # Step 2: extract prior history for the current turn
    history = extract_history_for_turn(messages)

    # Step 3: only the newest 2 prior messages are returned (excluding Current Q3)
    assert [msg.content for msg in history] == ["Q2", "A2"]


# Cell 3: Node 1 (understand_question_node) tests


def test_understand_question_node_cleans_whitespace_and_initializes_subqueries():
    # Step 1: fake state with padded question
    state = build_initial_turn_state("conv-1", "   What is the return policy?   ")

    # Step 2: run Node 1
    update = understand_question_node(state)

    # Step 3: trimmed question is stored for downstream nodes
    assert update["user_question"] == "What is the return policy?"
    assert update["rag_query"] == "What is the return policy?"
    assert update["mcp_query"] == "What is the return policy?"


# Cell 4: Node 2 (route_question_node) and conditional edge tests


@pytest.mark.parametrize(
    ("question", "expected_route"),
    [
        ("Hello!", "general"),
        ("What is the return policy?", "rag"),
        ("What laptops are available?", "mcp"),
        ("Show me available laptops and explain the return policy.", "mixed"),
    ],
)
async def test_route_question_node_and_select_route_edge(question, expected_route):
    # Step 1: build state and run Node 1
    state = build_initial_turn_state("conv-route", question)
    state.update(understand_question_node(state))

    # Step 2: run Node 2 and the conditional edge selector
    route_update = await route_question_node(state)
    state.update(route_update)
    chosen_edge = select_route_edge(state)

    # Step 3: verify route, reason, and conditional edge match
    assert route_update["route"] == expected_route
    assert chosen_edge == expected_route
    assert route_update["route_reason"]


async def test_route_question_node_splits_mixed_subqueries():
    # Step 1: prepare a mixed question
    state = build_initial_turn_state(
        "conv-mixed",
        "Show me available laptops and explain the return policy.",
    )
    state.update(understand_question_node(state))

    # Step 2: run Node 2
    update = await route_question_node(state)

    # Step 3: catalog and policy queries are cleanly separated
    assert update["route"] == "mixed"
    assert update["mcp_query"] == "Show me available laptops"
    assert update["rag_query"] == "explain the return policy"


def test_select_route_edge_defaults_safely_to_general():
    # Step 1: state with missing route
    # Step 2 & 3: falls back cleanly to "general"
    assert select_route_edge({}) == "general"


# Cell 5: Node 5 (combine_results_node) tests


def test_combine_results_node_returns_empty_string_when_no_context_present():
    # Step 1: clean state with no RAG docs or MCP results
    state = build_initial_turn_state("conv-empty", "Hi")

    # Step 2: run Node 5
    update = combine_results_node(state)

    # Step 3: nothing is invented when no evidence exists
    assert update["combined_context"] == ""


def test_combine_results_node_merges_rag_docs_and_mcp_outputs_cleanly():
    # Step 1: state containing one FAQ doc and one successful MCP tool output
    state = build_initial_turn_state("conv-both", "Laptops and return policy?")
    state["retrieved_docs"] = [
        {
            "content": "Returns are accepted within 30 days.",
            "source": "returns-faq.md",
            "source_path": "faq/returns-faq.md",
            "document_type": "faq",
            "chunk_index": 0,
            "score": 0.85,
        }
    ]
    state["mcp_results"] = [
        {
            "tool": "search_products",
            "ok": True,
            "content": '<tool_data tool="search_products">\n{"products": [{"name": "Laptop"}]}\n</tool_data>',
            "raw_text": '{"products": [{"name": "Laptop"}]}',
        }
    ]

    # Step 2: run Node 5
    update = combine_results_node(state)

    # Step 3: both sections appear clearly separated
    combined = update["combined_context"]
    assert "<faq_context>" in combined
    assert "Returns are accepted within 30 days." in combined
    assert '<tool_data tool="search_products">' in combined
    assert '"name": "Laptop"' in combined


# Cell 6: compiled StateGraph end-to-end execution tests


async def test_run_chat_graph_executes_general_route_and_appends_ai_message():
    # Step 1: mock the general chat model function
    fake_general = AsyncMock(return_value="Hello! How can I help you shop today?")
    history = [
        HumanMessage(content="Earlier hi"),
        AIMessage(content="Earlier reply"),
    ]

    # Step 2: run the compiled LangGraph workflow
    result = await run_chat_graph(
        question="  Hi there!  ",
        conversation_id="conv-graph-1",
        history_messages=history,
        general_chat_fn=fake_general,
    )

    # Step 3: verify final answer, route, message append, and inputs passed to LLM
    assert result["conversation_id"] == "conv-graph-1"
    assert result["user_question"] == "Hi there!"
    assert result["route"] == "general"
    assert result["final_answer"] == "Hello! How can I help you shop today?"
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == "Hello! How can I help you shop today?"

    sent_history, sent_question = fake_general.call_args.args
    assert [msg.content for msg in sent_history] == ["Earlier hi", "Earlier reply"]
    assert sent_question == "Hi there!"


async def test_run_chat_graph_propagates_ollama_errors():
    # Step 1: mock Ollama being unreachable
    fake_general = AsyncMock(side_effect=OllamaConnectionError("Ollama down"))

    # Step 2 & 3: error propagates cleanly so FastAPI can return HTTP 503
    with pytest.raises(OllamaConnectionError):
        await run_chat_graph(
            question="Hi",
            conversation_id="conv-err",
            general_chat_fn=fake_general,
        )
