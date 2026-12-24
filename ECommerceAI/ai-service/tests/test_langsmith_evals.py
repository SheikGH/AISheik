"""
Evaluation dataset loading and heuristic evaluators (Phase E).

These tests never need Ollama, Chroma, MCP, or LangSmith cloud.
"""

# Cell 1: imports
from evals.dataset_loader import list_datasets, load_jsonl_dataset
from evals.evaluators.answer import (
    evaluate_answer_correctness,
    evaluate_answer_faithfulness,
    evaluate_source_attribution,
)
from evals.evaluators.mcp_tools import evaluate_mcp_case
from evals.evaluators.retrieval import (
    evaluate_context_precision,
    evaluate_context_recall,
    evaluate_retrieval_relevance,
)
from evals.run_eval import run_mcp_suite, run_rag_suite, run_router_suite


# Cell 2: datasets load and include required keys
def test_rag_and_mcp_datasets_load():
    # Step 1: list datasets
    names = list_datasets()

    # Step 2: required Phase E / Phase 8 Unit 1 files exist
    assert "rag_dev" in names
    assert "rag_advanced_dev" in names
    assert "mcp_dev" in names
    assert "router_dev" in names
    assert "general_dev" in names
    assert "orders_dev" in names
    assert "mixed_dev" in names
    assert "unsupported_dev" in names

    # Step 3: rows have inputs/outputs/metadata
    rag_rows = load_jsonl_dataset("rag_dev")
    assert len(rag_rows) >= 8
    assert "question" in rag_rows[0]["inputs"]
    assert "reference_answer" in rag_rows[0]["outputs"]
    assert "requires_human_review" in rag_rows[0]["metadata"]

    mcp_rows = load_jsonl_dataset("mcp_dev")
    assert any(row["inputs"]["scenario"] == "backend_unavailable" for row in mcp_rows)
    assert any(row["inputs"]["scenario"] == "incorrect_tool_selection" for row in mcp_rows)


# Cell 3: retrieval relevance hits expected FAQ source
def test_retrieval_relevance_and_recall():
    # Step 1: one labelled RAG example
    example = {
        "inputs": {"question": "How long does standard shipping take?"},
        "outputs": {"expected_sources": ["shipping-faq.md"]},
        "metadata": {},
    }
    prediction = {
        "sources": [{"source": "shipping-faq.md", "source_path": "faq/shipping-faq.md"}],
    }

    # Step 2: score retrieval layer only
    relevance = evaluate_retrieval_relevance(example, prediction)
    precision = evaluate_context_precision(example, prediction)
    recall = evaluate_context_recall(example, prediction)

    # Step 3: all pass for a perfect source hit
    assert relevance.score == 1.0
    assert precision.score == 1.0
    assert recall.score == 1.0
    assert relevance.metadata["evaluator_type"] == "heuristic"


# Cell 4: unrelated question should have empty sources
def test_retrieval_not_found_case():
    example = {
        "inputs": {"question": "moon tickets?"},
        "outputs": {"expected_sources": [], "expect_not_found": True},
        "metadata": {},
    }
    good = evaluate_retrieval_relevance(example, {"sources": []})
    bad = evaluate_retrieval_relevance(example, {"sources": [{"source": "shipping-faq.md"}]})
    assert good.score == 1.0
    assert bad.score == 0.0


# Cell 5: answer faithfulness / correctness / attribution
def test_answer_evaluators_on_grounded_reply():
    example = {
        "inputs": {"question": "How long does standard shipping take?"},
        "outputs": {
            "reference_answer": "Standard shipping takes 3 to 5 business days inside the country.",
            "expected_sources": ["shipping-faq.md"],
            "must_include": ["3 to 5", "business days"],
        },
        "metadata": {},
    }
    prediction = {
        "answer": "Standard shipping takes 3 to 5 business days inside the country.",
        "sources": [{"source": "shipping-faq.md"}],
        "context_text": "Standard shipping takes 3 to 5 business days inside the country.",
    }

    faithfulness = evaluate_answer_faithfulness(example, prediction)
    correctness = evaluate_answer_correctness(example, prediction)
    attribution = evaluate_source_attribution(example, prediction)

    assert faithfulness.score == 1.0
    assert correctness.score == 1.0
    assert attribution.score == 1.0


# Cell 6: MCP correct tool selection and args
def test_mcp_evaluator_accepts_correct_search():
    example = {
        "inputs": {"scenario": "product_search", "question": "Search for laptops"},
        "outputs": {
            "expected_tool": "search_products",
            "expected_args_contains": {"search_term": "laptop"},
            "expect_success": True,
            "must_include_in_answer": ["laptop"],
        },
        "metadata": {},
    }
    prediction = {
        "tools_used": ["search_products"],
        "tool_args": {"search_term": "laptop"},
        "mcp_results": [{"tool": "search_products", "ok": True, "args": {"search_term": "laptop"}}],
        "success": True,
        "answer": "We found a Laptop in the catalog.",
    }

    results = {item.key: item for item in evaluate_mcp_case(example, prediction)}
    assert results["mcp_tool_selection"].score == 1.0
    assert results["mcp_tool_args"].score == 1.0
    assert results["mcp_tool_success"].score == 1.0
    assert results["mcp_answer_accuracy"].score == 1.0


# Cell 7: MCP incorrect tool selection is caught
def test_mcp_evaluator_flags_wrong_tool():
    example = {
        "inputs": {"scenario": "incorrect_tool_selection"},
        "outputs": {
            "expected_tool": "search_products",
            "forbidden_tools": ["get_categories"],
            "expect_success": True,
        },
        "metadata": {},
    }
    prediction = {
        "tools_used": ["get_categories"],
        "mcp_results": [{"tool": "get_categories", "ok": True, "args": {}}],
        "success": True,
        "answer": "Here are the categories.",
    }

    results = {item.key: item for item in evaluate_mcp_case(example, prediction)}
    assert results["mcp_tool_selection"].score == 0.0


# Cell 8: MCP error handling path
def test_mcp_evaluator_error_handling():
    example = {
        "inputs": {"scenario": "backend_unavailable"},
        "outputs": {
            "expected_tool": "search_products",
            "expect_success": False,
            "expect_error_handled": True,
        },
        "metadata": {},
    }
    prediction = {
        "tools_used": ["search_products"],
        "success": False,
        "error_handled": True,
        "answer": "The live store catalog is temporarily unavailable. Please try again later.",
        "mcp_results": [{"tool": "search_products", "ok": False, "args": {"search_term": "headphones"}}],
    }

    results = {item.key: item for item in evaluate_mcp_case(example, prediction)}
    assert results["mcp_tool_success"].score == 1.0
    assert results["mcp_error_handling"].score == 1.0


# Cell 9: full fixture suites run without external services
def test_fixture_suites_run_end_to_end():
    # Step 1: run each suite in fixture mode
    rag = run_rag_suite(use_live=False)
    mcp = run_mcp_suite()
    router = run_router_suite(use_live=False)

    # Step 2: reports include averages and human-review lists
    assert rag["example_count"] >= 8
    assert rag["averages"]["retrieval_relevance"] == 1.0
    assert rag["averages"]["answer_correctness"] == 1.0
    assert "context_relevance" in rag["averages"]
    assert "Can I return a damaged product?" in rag["human_review_questions"]

    assert mcp["example_count"] >= 7
    assert mcp["averages"]["mcp_tool_selection"] < 1.0  # intentional wrong-tool fixture
    assert "backend_unavailable" in mcp["human_review_questions"]

    assert router["averages"]["router_route_accuracy"] == 1.0


# Cell 10: missing dataset fails clearly
def test_missing_dataset_raises():
    try:
        load_jsonl_dataset("does_not_exist_dataset")
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass
