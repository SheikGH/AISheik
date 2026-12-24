"""
Unit tests for existing RAG integration inside LangGraph (Phase D).

Covers:
  1) Node 3 (rag_retrieval_node) calling existing retrieval_service.retrieve_relevant_chunks()
  2) Source metadata creation via existing rag_chain.build_sources()
  3) Conditional edge selector after RAG (select_after_rag_edge: "rag" -> combine_results, "mixed" -> mcp_tool_execution)
  4) Missing context -> fixed NOT_FOUND_ANSWER without calling the chat LLM
  5) Model replying NOT_FOUND_ANSWER -> clears rag_sources so nothing misleading is cited
  6) ChromaDB VectorStoreError -> safe RAG_UNAVAILABLE_REPLY fallback
  7) Ollama errors during retrieval/generation propagate cleanly for FastAPI HTTP mapping
"""

# Cell 1: imports and sample retrieved chunk helper
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage
import pytest

from app.graph.nodes import rag_retrieval_node, select_after_rag_edge
from app.graph.state import build_initial_turn_state
from tests.graph_helpers import run_owned_chat_graph as run_chat_graph
from app.graph.question_rules import RAG_UNAVAILABLE_REPLY
from app.services.exceptions import OllamaConnectionError, VectorStoreError
from app.services.rag_chain import NOT_FOUND_ANSWER


def sample_shipping_match() -> dict:
    return {
        "content": "Standard shipping takes 3 to 5 business days inside the country.",
        "source": "shipping-faq.md",
        "source_path": "faq/shipping-faq.md",
        "document_type": "faq",
        "chunk_index": 0,
        "score": 0.842,
    }


# Cell 2: unit tests for rag_retrieval_node and select_after_rag_edge


async def test_rag_retrieval_node_returns_matches_and_source_metadata(monkeypatch):
    # Step 1: mock existing retrieval_service.retrieve_relevant_chunks
    fake_retrieve = AsyncMock(return_value=[sample_shipping_match()])
    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", fake_retrieve)

    state = build_initial_turn_state("conv-rag-1", "How long does standard shipping take?")
    state["rag_query"] = "How long does standard shipping take?"

    # Step 2: run Node 3
    update = await rag_retrieval_node(state)

    # Step 3: verify retrieved_docs and built rag_sources metadata
    fake_retrieve.assert_awaited_once_with("How long does standard shipping take?")
    assert len(update["retrieved_docs"]) == 1
    assert update["rag_error"] is None
    assert len(update["rag_sources"]) == 1
    assert update["rag_sources"][0]["source"] == "shipping-faq.md"
    assert update["rag_sources"][0]["source_path"] == "faq/shipping-faq.md"
    assert update["rag_sources"][0]["score"] == 0.842


async def test_rag_retrieval_node_catches_vector_store_error(monkeypatch):
    # Step 1: simulate ChromaDB outage
    monkeypatch.setattr(
        "app.graph.nodes.retrieve_relevant_chunks",
        AsyncMock(side_effect=VectorStoreError("ChromaDB locked")),
    )
    state = build_initial_turn_state("conv-rag-err", "What is the return policy?")
    state["rag_query"] = "What is the return policy?"

    # Step 2: run Node 3
    update = await rag_retrieval_node(state)

    # Step 3: safe fallback stored in rag_error, empty docs and sources
    assert update["retrieved_docs"] == []
    assert update["rag_sources"] == []
    assert update["rag_error"] == RAG_UNAVAILABLE_REPLY


def test_select_after_rag_edge_routes_pure_rag_vs_mixed():
    # Step 1 & 2 & 3: pure RAG skips MCP; mixed continues to MCP
    assert select_after_rag_edge({"route": "rag"}) == "combine_results"
    assert select_after_rag_edge({"route": "mixed"}) == "mcp_tool_execution"


# Cell 3: full StateGraph execution tests for RAG route


async def test_chat_graph_answers_faq_question_with_sources_and_skips_mcp(monkeypatch):
    # Step 1: mock RAG retrieval and grounded answer; guard MCP and general chat
    fake_retrieve = AsyncMock(return_value=[sample_shipping_match()])
    fake_grounded = AsyncMock(return_value="Standard shipping takes 3 to 5 business days [1].")
    fake_mcp = AsyncMock(side_effect=AssertionError("MCP must not run for pure RAG question"))
    fake_general = AsyncMock(side_effect=AssertionError("General chat must not run for pure RAG question"))

    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", fake_retrieve)
    monkeypatch.setattr("app.graph.nodes.ask_grounded_question", fake_grounded)
    monkeypatch.setattr("app.graph.nodes.ask_mcp_via_graph", fake_mcp)

    # Step 2: run the compiled StateGraph
    result = await run_chat_graph(
        question="How long does standard shipping take?",
        conversation_id="conv-faq-1",
        general_chat_fn=fake_general,
    )

    # Step 3: verify grounded answer, combined_context, source references, and AIMessage
    assert result["route"] == "rag"
    assert result["final_answer"] == "Standard shipping takes 3 to 5 business days [1]."
    assert len(result["rag_sources"]) == 1
    assert result["rag_sources"][0]["source_path"] == "faq/shipping-faq.md"
    assert result["rag_sources"][0]["citation_index"] == 1
    assert "<faq_context>" in result["combined_context"]
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == "Standard shipping takes 3 to 5 business days [1]."


async def test_chat_graph_returns_not_found_without_calling_llm_when_no_docs_match(monkeypatch):
    # Step 1: retrieval returns no relevant chunks; grounded LLM must NOT be called
    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", AsyncMock(return_value=[]))
    fake_grounded = AsyncMock(side_effect=AssertionError("LLM must not be called when retrieval finds nothing"))
    monkeypatch.setattr("app.graph.nodes.ask_grounded_question", fake_grounded)

    # Step 2: run the compiled StateGraph
    result = await run_chat_graph(
        question="What is your international drone shipping policy?",
        conversation_id="conv-faq-missing",
        general_chat_fn=AsyncMock(),
    )

    # Step 3: fixed NOT_FOUND_ANSWER returned with empty sources
    assert result["route"] == "rag"
    assert result["final_answer"] == NOT_FOUND_ANSWER
    assert result["rag_sources"] == []
    assert result["combined_context"] == ""


async def test_chat_graph_clears_sources_when_model_replies_not_found(monkeypatch):
    # Step 1: weak chunk retrieved, but model honestly replies NOT_FOUND_ANSWER
    monkeypatch.setattr("app.graph.nodes.retrieve_relevant_chunks", AsyncMock(return_value=[sample_shipping_match()]))
    monkeypatch.setattr("app.graph.nodes.ask_grounded_question", AsyncMock(return_value=NOT_FOUND_ANSWER))

    # Step 2: run the compiled StateGraph
    result = await run_chat_graph(
        question="What is your overnight shipping fee?",
        conversation_id="conv-faq-model-not-found",
        general_chat_fn=AsyncMock(),
    )

    # Step 3: sources are cleared so no misleading citations are kept
    assert result["final_answer"] == NOT_FOUND_ANSWER
    assert result["rag_sources"] == []


async def test_chat_graph_returns_safe_fallback_when_chromadb_is_unavailable(monkeypatch):
    # Step 1: simulate ChromaDB outage during retrieval; LLM must NOT be called
    monkeypatch.setattr(
        "app.graph.nodes.retrieve_relevant_chunks",
        AsyncMock(side_effect=VectorStoreError("ChromaDB unavailable")),
    )
    fake_grounded = AsyncMock(side_effect=AssertionError("LLM must not run when ChromaDB is down"))
    monkeypatch.setattr("app.graph.nodes.ask_grounded_question", fake_grounded)

    # Step 2: run the compiled StateGraph
    result = await run_chat_graph(
        question="What is the return policy?",
        conversation_id="conv-chroma-down",
        general_chat_fn=AsyncMock(),
    )

    # Step 3: safe RAG_UNAVAILABLE_REPLY returned
    assert result["route"] == "rag"
    assert result["rag_error"] == RAG_UNAVAILABLE_REPLY
    assert result["final_answer"] == RAG_UNAVAILABLE_REPLY
    assert result["rag_sources"] == []


async def test_chat_graph_propagates_ollama_error_during_rag_retrieval(monkeypatch):
    # Step 1: Ollama is down when embedding the customer's question
    monkeypatch.setattr(
        "app.graph.nodes.retrieve_relevant_chunks",
        AsyncMock(side_effect=OllamaConnectionError("Could not reach Ollama")),
    )

    # Step 2 & 3: Ollama error propagates so FastAPI returns HTTP 503
    with pytest.raises(OllamaConnectionError):
        await run_chat_graph(
            question="What is the return policy?",
            conversation_id="conv-rag-ollama-down",
            general_chat_fn=AsyncMock(),
        )
