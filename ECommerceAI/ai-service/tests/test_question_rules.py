"""
Tests for app/graph/question_rules.py and combined RAG + MCP routing in POST /api/ai/chat.

Verifies:
  1) Keyword route classification for RAG, MCP, Mixed, and General questions
  2) Mixed question splitting into focused MCP and RAG sub-questions
  3) Full HTTP POST /api/ai/chat compatibility with Angular's ChatResponse schema

The routing pipeline itself (RAG / MCP / Mixed / General execution and fallbacks) is tested
in the LangGraph test files: test_langgraph_rag_node.py, test_langgraph_mcp_node.py,
test_langgraph_combined.py, and test_langgraph_basic.py.
"""

# Cell 1: imports
from unittest.mock import AsyncMock

import pytest

from app.graph.question_rules import classify_question, split_mixed_question


# Cell 2: route classification tests


@pytest.mark.parametrize(
    ("question", "expected_route"),
    [
        # Knowledge-based (RAG) questions
        ("What is the return policy?", "rag"),
        ("Can I return a damaged product?", "rag"),
        ("How long does standard shipping take?", "rag"),
        ("How can I reset my password?", "rag"),
        ("Which payment methods are supported?", "rag"),
        ("How can I track my order?", "rag"),
        # Live catalog (MCP) questions
        ("What laptops are available?", "mcp"),
        ("What products are available?", "mcp"),
        ("What categories do you have?", "mcp"),
        ("Show me details for product 1", "mcp"),
        ("How much do headphones cost?", "mcp"),
        ("Are mobiles in stock right now?", "mcp"),
        # Ownership-scoped order tools (still mcp route; not FAQ how-to)
        ("What are my orders?", "mcp"),
        ("Show my orders", "mcp"),
        ("Status of order 42", "mcp"),
        ("List my order history", "mcp"),
        # Mixed (MCP + RAG) questions
        ("Show me available laptops and explain the return policy.", "mixed"),
        ("Do you have headphones in stock and how long does shipping take?", "mixed"),
        ("What is the price of Laptop and can I get a refund if damaged?", "mixed"),
        # General chat questions
        ("Hi", "general"),
        ("Hello there!", "general"),
        ("How does this shopping application work?", "general"),
        ("What is a shopping cart?", "general"),
    ],
)
def test_classify_question_picks_expected_route(question, expected_route):
    # Step 1 & 2: classify the customer message
    route = classify_question(question)

    # Step 3: verify expected route
    assert route == expected_route


# Cell 3: mixed question splitting tests


def test_split_mixed_question_separates_catalog_and_policy_clauses():
    # Step 1: a realistic mixed customer question
    question = "Show me available laptops and explain the return policy."

    # Step 2: split into MCP and RAG sub-questions
    mcp_part, rag_part = split_mixed_question(question)

    # Step 3: each side receives only its relevant half
    assert mcp_part == "Show me available laptops"
    assert rag_part == "explain the return policy"


def test_split_mixed_question_falls_back_to_full_question_when_not_splittable():
    # Step 1: a single-clause mixed question with no conjunction
    question = "What is the shipping cost for laptops?"

    # Step 2: split
    mcp_part, rag_part = split_mixed_question(question)

    # Step 3: falls back cleanly without losing text
    assert mcp_part == question
    assert rag_part == question


# Cell 4: end-to-end POST /api/ai/chat HTTP route test (Angular contract preserved)


def test_chat_endpoint_routes_mixed_question_and_preserves_response_schema(client, monkeypatch):
    # Step 1: mock MCP and RAG inside the LangGraph workflow nodes
    monkeypatch.setattr(
        "app.graph.nodes.ask_mcp_via_graph",
        AsyncMock(
            return_value={
                "answer": "1 Laptop available at $2,500.",
                "tools_used": ["search_products"],
                "mcp_results": [
                    {
                        "tool": "search_products",
                        "ok": True,
                        "content": '<tool_data tool="search_products">{"products":[{"name":"Laptop"}]}</tool_data>',
                        "raw_text": '{"products":[{"name":"Laptop"}]}',
                    }
                ],
            }
        ),
    )
    monkeypatch.setattr(
        "app.graph.nodes.retrieve_relevant_chunks",
        AsyncMock(
            return_value=[
                {
                    "content": "Return eligible items via My Orders.",
                    "source": "returns-faq.md",
                    "source_path": "faq/returns-faq.md",
                    "document_type": "faq",
                    "chunk_index": 0,
                    "score": 0.9,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        "app.graph.nodes.ask_grounded_question",
        AsyncMock(return_value="Return eligible items via My Orders [1]."),
    )

    # Step 2: call POST /api/ai/chat exactly as Angular does
    response = client.post(
        "/api/ai/chat",
        json={
            "message": "Show me available laptops and explain the return policy.",
            "conversation_id": "conv-mixed-1",
        },
    )

    # Step 3: verify exact ChatResponse fields and combined content
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {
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
    assert body["conversation_id"] == "conv-mixed-1"
    assert "1 Laptop available at $2,500." in body["assistant_message"]
    assert "Return eligible items via My Orders [1]." in body["assistant_message"]
    assert isinstance(body["sources"], list)
