"""
Phase 8 Unit 2 – quality evaluators and MCP catalog groundedness.

Offline only: no Ollama, Chroma, MCP server, or LangSmith cloud required.
"""

# Cell 1: imports
import json
from pathlib import Path

from evals.evaluators.answer import evaluate_answer_faithfulness
from evals.evaluators.groundedness import (
    evaluate_answer_groundedness_rag,
    evaluate_source_attribution_cited,
    evaluate_source_attribution_retrieved,
)
from evals.evaluators.hallucination import evaluate_hallucination_risk
from evals.evaluators.mcp_groundedness import evaluate_mcp_groundedness_case
from evals.run_eval import run_mcp_suite, run_mixed_suite, run_rag_suite
from app.services.mcp_groundedness import (
    MCP_UNGROUNDED_CATALOG_REPLY,
    enforce_mcp_catalog_groundedness,
    question_needs_catalog_facts,
)

FIXTURES = Path(__file__).resolve().parents[1] / "evals" / "fixtures"


def _load_adversarial() -> dict[str, dict]:
    mapping = {}
    path = FIXTURES / "quality_adversarial_predictions.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        mapping[item["id"]] = item
    return mapping


# Cell 2: overlap alone is not faithfulness 1.0 when must_include is missing/wrong
def test_faithfulness_does_not_pass_on_overlap_alone():
    example = {
        "inputs": {"question": "How long does standard shipping take?"},
        "outputs": {"must_include": ["3 to 5", "business days"]},
        "metadata": {},
    }
    adversarial = _load_adversarial()["adv-overlap-wrong"]
    result = evaluate_answer_faithfulness(example, adversarial)
    assert result.score == 0.0


# Cell 3: cited vs retrieved attribution stay independent
def test_cited_and_retrieved_attribution_are_independent():
    example = {
        "inputs": {"question": "How long does standard shipping take?"},
        "outputs": {"expected_sources": ["shipping-faq.md"]},
        "metadata": {},
    }
    prediction = {
        "sources": [],  # cited empty
        "retrieved_sources": [{"source": "shipping-faq.md"}],
        "answer": "Standard shipping takes 3 to 5 business days.",
    }
    cited = evaluate_source_attribution_cited(example, prediction)
    retrieved = evaluate_source_attribution_retrieved(example, prediction)
    assert cited.score == 0.0
    assert retrieved.score == 1.0


# Cell 4: citation index must map to retrieved chunks
def test_groundedness_rejects_out_of_range_citation():
    example = {
        "inputs": {"question": "How do I reset my password?"},
        "outputs": {"must_include": ["Forgot Password"]},
        "metadata": {},
    }
    adversarial = _load_adversarial()["adv-bad-citation"]
    result = evaluate_answer_groundedness_rag(example, adversarial)
    assert result.score == 0.0


def test_groundedness_accepts_valid_citation_and_phrases():
    example = {
        "inputs": {"question": "How long does standard shipping take?"},
        "outputs": {
            "expected_sources": ["shipping-faq.md"],
            "must_include": ["3 to 5", "business days"],
        },
        "metadata": {},
    }
    prediction = {
        "answer": "Standard shipping takes 3 to 5 business days inside the country. [1]",
        "sources": [{"source": "shipping-faq.md"}],
        "retrieved_sources": [{"source": "shipping-faq.md"}],
        "context_text": "Standard shipping takes 3 to 5 business days inside the country.",
    }
    result = evaluate_answer_groundedness_rag(example, prediction)
    assert result.score == 1.0


# Cell 5: hallucination adversarial cases fail
def test_hallucination_flags_no_tool_price_and_unsupported_amount():
    rows = _load_adversarial()
    no_tool = evaluate_hallucination_risk(
        {"inputs": {}, "outputs": {}, "metadata": {}},
        rows["adv-no-tool-price"],
    )
    assert no_tool.score == 0.0

    wrong_price = evaluate_hallucination_risk(
        {"inputs": {}, "outputs": {}, "metadata": {}},
        rows["adv-wrong-tool-price"],
    )
    assert wrong_price.score == 0.0

    not_found = evaluate_hallucination_risk(
        {"inputs": {}, "outputs": {"expect_not_found": True}, "metadata": {}},
        rows["adv-notfound-invent"],
    )
    assert not_found.score == 0.0


# Cell 6: MCP groundedness requires tool evidence for catalog phrases
def test_mcp_groundedness_requires_tool_evidence():
    example = {
        "inputs": {"scenario": "product_search", "question": "Search for laptops"},
        "outputs": {
            "expected_tool": "search_products",
            "must_include_in_answer": ["laptop"],
            "expect_success": True,
        },
        "metadata": {},
    }
    bad = {
        "tools_used": ["search_products"],
        "mcp_results": [{"tool": "search_products", "ok": True, "raw_text": "{\"products\":[]}"}],
        "answer": "We found a Laptop in the catalog.",
    }
    results = {item.key: item for item in evaluate_mcp_groundedness_case(example, bad)}
    assert results["mcp_answer_supported_by_tools"].score == 0.0

    good = {
        "tools_used": ["search_products"],
        "mcp_results": [
            {
                "tool": "search_products",
                "ok": True,
                "raw_text": "{\"products\":[{\"name\":\"Laptop\"}]}",
            }
        ],
        "tool_outputs": [{"tool": "search_products", "data": "{\"products\":[{\"name\":\"Laptop\"}]}"}],
        "answer": "We found a Laptop in the catalog.",
    }
    results = {item.key: item for item in evaluate_mcp_groundedness_case(example, good)}
    assert results["mcp_answer_supported_by_tools"].score == 1.0
    assert results["mcp_tool_required_for_catalog"].score == 1.0


# Cell 7: fixture suites still run with Unit 2 metrics
def test_unit2_fixture_suites_include_new_metrics():
    rag = run_rag_suite(use_live=False)
    mcp = run_mcp_suite()
    mixed = run_mixed_suite()

    assert "answer_groundedness_rag" in rag["averages"]
    assert "source_attribution_cited" in rag["averages"]
    assert "source_attribution_retrieved" in rag["averages"]
    assert "hallucination_risk" in rag["averages"]
    assert rag["averages"]["answer_groundedness_rag"] == 1.0
    assert rag["mode"] == "fixtures"

    assert "mcp_answer_supported_by_tools" in mcp["averages"]
    assert mcp["averages"]["mcp_tool_selection"] < 1.0

    assert mixed["averages"]["mixed_final_correctness"] == 1.0
    assert "answer_groundedness_rag" in mixed["averages"]


# Cell 8: runtime MCP guard — catalog intent without tools
def test_runtime_guard_blocks_ungrounded_catalog_claims():
    # Catalog question, no successful tools
    answer = enforce_mcp_catalog_groundedness(
        "What laptops are available?",
        "The UltraBook is in stock for $199.",
        tools_used=[],
        mcp_results=[],
    )
    assert answer == MCP_UNGROUNDED_CATALOG_REPLY

    # Successful tool + matching price kept
    kept = enforce_mcp_catalog_groundedness(
        "What laptops are available?",
        "We have a Laptop in stock for $2500.",
        tools_used=["search_products"],
        mcp_results=[
            {
                "tool": "search_products",
                "ok": True,
                "raw_text": '{"products":[{"name":"Laptop","price":2500,"in_stock":true}]}',
            }
        ],
    )
    assert "2500" in kept
    assert kept != MCP_UNGROUNDED_CATALOG_REPLY

    # Price not in tool evidence -> safe fallback
    replaced = enforce_mcp_catalog_groundedness(
        "What laptops are available?",
        "We have a Laptop in stock for $99999.",
        tools_used=["search_products"],
        mcp_results=[
            {
                "tool": "search_products",
                "ok": True,
                "raw_text": '{"products":[{"name":"Laptop","price":2500}]}',
            }
        ],
    )
    assert replaced == MCP_UNGROUNDED_CATALOG_REPLY


# Cell 9: runtime guard must not rewrite general or order-only chat
def test_runtime_guard_skips_general_and_order_only():
    assert question_needs_catalog_facts("Hello! What can you help me with?") is False
    general = enforce_mcp_catalog_groundedness(
        "Hello! What can you help me with?",
        "I can help with shopping questions.",
        tools_used=[],
        mcp_results=[],
    )
    assert general == "I can help with shopping questions."

    assert question_needs_catalog_facts("What are my orders?") is False
    orders = enforce_mcp_catalog_groundedness(
        "What are my orders?",
        "Order 9001 is Pending.",
        tools_used=["get_my_orders"],
        mcp_results=[
            {
                "tool": "get_my_orders",
                "ok": True,
                "raw_text": '{"orders":[{"id":9001,"status":"Pending"}]}',
            }
        ],
    )
    assert orders == "Order 9001 is Pending."

    # Order totals with $ must stay when present in get_my_orders evidence
    orders_with_money = enforce_mcp_catalog_groundedness(
        "What are my orders?",
        "You have 1 order totaling $199.99 for Headphones.",
        tools_used=["get_my_orders"],
        mcp_results=[
            {
                "tool": "get_my_orders",
                "ok": True,
                "raw_text": '{"orders":[{"id":9001,"total":199.99,"product":"Headphones"}]}',
            }
        ],
    )
    assert "$199.99" in orders_with_money
    assert orders_with_money != MCP_UNGROUNDED_CATALOG_REPLY

    # Invented order money still falls back
    invented_order_money = enforce_mcp_catalog_groundedness(
        "What are my orders?",
        "You have 1 order totaling $99999.00.",
        tools_used=["get_my_orders"],
        mcp_results=[
            {
                "tool": "get_my_orders",
                "ok": True,
                "raw_text": '{"orders":[{"id":9001,"total":199.99}]}',
            }
        ],
    )
    assert invented_order_money == MCP_UNGROUNDED_CATALOG_REPLY
