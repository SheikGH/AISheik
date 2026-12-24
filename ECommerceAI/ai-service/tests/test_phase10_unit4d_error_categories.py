"""
Unit 4D internal error categories.

These tests check the log label and the existing public sentence.
They do not call live Ollama, Chroma, or the database.
"""

import logging

import pytest

from app.graph.nodes import generate_final_answer_node, mcp_tool_execution_node, rag_retrieval_node
from app.graph.question_rules import MCP_UNAVAILABLE_REPLY, RAG_UNAVAILABLE_REPLY
from app.services.exceptions import (
    ChatDeadlineExceeded,
    McpServiceError,
    OllamaConnectionError,
    OllamaTimeoutError,
    VectorIndexOutdatedError,
    VectorStoreError,
    classify_ai_error,
)


def test_classifier_checks_specific_types_before_parents():
    assert classify_ai_error(OllamaTimeoutError("slow")) == "model_timeout"
    assert classify_ai_error(OllamaConnectionError("down")) == "model_unavailable"
    assert classify_ai_error(VectorIndexOutdatedError("stamp differs")) == "vector_index_outdated"
    assert classify_ai_error(VectorStoreError("cannot search")) == "rag_failure"
    assert classify_ai_error(McpServiceError("mcp down")) == "mcp_failure"
    assert classify_ai_error(ChatDeadlineExceeded("too long")) == "request_deadline"
    assert classify_ai_error(RuntimeError("boom")) == "unexpected"


@pytest.mark.asyncio
async def test_outdated_faq_index_stays_a_normal_fallback(monkeypatch, caplog):
    question = "How long does standard shipping take?"

    async def raise_outdated(_query):
        raise VectorIndexOutdatedError("stamp differs from nomic-embed-text")

    monkeypatch.setattr(
        "app.graph.nodes.traced_retrieve_relevant_chunks",
        raise_outdated,
    )

    with caplog.at_level(logging.WARNING):
        result = await rag_retrieval_node({"rag_query": question, "route": "rag"})

    assert result["rag_error"] == RAG_UNAVAILABLE_REPLY
    assert result["retrieved_docs"] == []
    matching = [record.message for record in caplog.records if "category=vector_index_outdated" in record.message]
    assert matching
    assert "route=rag" in matching[-1]
    assert question not in matching[-1]
    assert "nomic-embed-text" not in matching[-1]


@pytest.mark.asyncio
async def test_mcp_outage_stays_a_normal_fallback(monkeypatch, caplog):
    question = "Do you sell headphones?"

    async def raise_mcp(*_args, **_kwargs):
        raise McpServiceError("catalog token should not be logged")

    monkeypatch.setattr("app.graph.nodes.ask_mcp_via_graph", raise_mcp)

    with caplog.at_level(logging.WARNING):
        result = await mcp_tool_execution_node({"mcp_query": question, "route": "mcp", "messages": []})

    assert result["mcp_error"] == MCP_UNAVAILABLE_REPLY
    assert result["mcp_results"] == []
    matching = [record.message for record in caplog.records if "category=mcp_failure" in record.message]
    assert matching
    assert question not in matching[-1]
    assert "catalog token" not in matching[-1]


@pytest.mark.asyncio
async def test_failed_plan_keeps_the_safe_reply(caplog):
    with caplog.at_level(logging.INFO):
        result = await generate_final_answer_node(
            {
                "route": "agent",
                "user_question": "Cancel private order 88421",
                "messages": [],
                "plan_status": "failed",
                "plan_errors": ("invalid",),
            }
        )

    assert "valid business plan" in result["final_answer"]
    assert "88421" not in result["final_answer"]
    matching = [record.message for record in caplog.records if "category=agent_planning_failure" in record.message]
    assert matching
    assert "88421" not in matching[-1]


def test_missing_token_logs_authentication_and_keeps_the_401_body(anonymous_client, caplog):
    with caplog.at_level(logging.WARNING):
        response = anonymous_client.post(
            "/api/ai/chat",
            json={"message": "Hello there friend"},
            headers={"X-Correlation-Id": "corr-auth-1"},
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "Missing Authorization bearer token."
    matching = [record.message for record in caplog.records if "category=authentication" in record.message]
    assert matching
    assert "correlation=corr-auth-1" in matching[-1]
    assert "Hello there friend" not in matching[-1]


def test_outdated_knowledge_index_keeps_the_409_sentence(client, monkeypatch, caplog):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(
        "app.api.knowledge_routes.answer_question",
        AsyncMock(side_effect=VectorIndexOutdatedError("stamp differs")),
    )

    with caplog.at_level(logging.WARNING):
        response = client.post(
            "/api/knowledge/ask",
            json={"question": "How long does standard shipping take?"},
            headers={"X-Correlation-Id": "corr-index-1"},
        )

    assert response.status_code == 409
    assert response.json()["detail"] == "The knowledge index is outdated. Please re-ingest the FAQ files."
    matching = [record.message for record in caplog.records if "category=vector_index_outdated" in record.message]
    assert matching
    assert "correlation=corr-index-1" in matching[-1]
    assert "How long does standard shipping take?" not in matching[-1]
