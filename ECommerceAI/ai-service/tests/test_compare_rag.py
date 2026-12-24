"""
Tests for Advanced RAG Step 5 evaluation (dataset + baseline vs advanced compare).

No Ollama/Chroma/LangSmith cloud required — fixture mode only.
"""

# Cell 1: imports
from evals.compare_rag import run_comparison, save_comparison_report
from evals.dataset_loader import list_datasets, load_jsonl_dataset
from evals.evaluators.context_relevance import evaluate_context_relevance
from evals.experiment_lib import run_experiment
from evals.run_eval import run_rag_advanced_suite


# Cell 2: advanced dataset covers the required case types
def test_rag_advanced_dataset_has_required_case_types():
    # Step 1: dataset is listed and loads
    assert "rag_advanced_dev" in list_datasets()
    rows = load_jsonl_dataset("rag_advanced_dev")

    # Step 2: collect case_type labels
    case_types = {row["metadata"]["case_type"] for row in rows}

    # Step 3: required Step 5 categories are present
    assert "direct_factual" in case_types
    assert "multi_chunk" in case_types
    assert "no_answer" in case_types
    assert "ambiguous" in case_types
    assert "similar_irrelevant" in case_types
    assert len(rows) >= 12


# Cell 3: context relevance evaluator
def test_context_relevance_scores_on_topic_context():
    example = {
        "inputs": {"question": "How long does standard shipping take?"},
        "outputs": {"expected_sources": ["shipping-faq.md"]},
        "metadata": {},
    }
    prediction = {
        "retrieved_sources": [{"source": "shipping-faq.md"}],
        "context_text": "Standard shipping takes 3 to 5 business days inside the country.",
    }

    result = evaluate_context_relevance(example, prediction)
    assert result.key == "context_relevance"
    assert result.score is not None and result.score >= 0.25


def test_context_relevance_empty_for_not_found():
    example = {
        "inputs": {"question": "moon tickets?"},
        "outputs": {"expect_not_found": True},
        "metadata": {},
    }
    good = evaluate_context_relevance(example, {"retrieved_sources": [], "context_text": ""})
    bad = evaluate_context_relevance(
        example,
        {
            "retrieved_sources": [{"source": "shipping-faq.md"}],
            "context_text": "Express shipping takes 1 to 2 business days.",
        },
    )
    assert good.score == 1.0
    assert bad.score == 0.0


# Cell 4: advanced suite and baseline vs advanced comparison (fixtures)
def test_rag_advanced_suite_and_comparison_prefer_advanced():
    # Step 1: advanced fixture suite runs
    advanced_suite = run_rag_advanced_suite(use_live=False)
    assert advanced_suite["suite"] == "rag_advanced"
    assert advanced_suite["example_count"] >= 12
    assert advanced_suite["averages"]["retrieval_relevance"] == 1.0
    assert advanced_suite["averages"]["answer_correctness"] == 1.0

    # Step 2: baseline vs advanced comparison
    report = run_comparison(use_live=False)
    assert report["name"] == "baseline_vs_advanced_rag"
    assert len(report["variants"]) == 2

    baseline = next(item for item in report["variants"] if item["profile_id"] == "baseline")
    advanced = next(item for item in report["variants"] if item["profile_id"] == "advanced")

    # Step 3: advanced should win overall correctness on this learning fixture set
    assert advanced["averages"]["answer_correctness"] > baseline["averages"]["answer_correctness"]
    assert advanced["averages"]["retrieval_relevance"] > baseline["averages"]["retrieval_relevance"]
    assert report["winners"]["answer_correctness"] == "advanced"

    # Step 4: report files can be written
    json_path, md_path = save_comparison_report(report)
    assert json_path.is_file()
    assert md_path.is_file()


# Cell 5: experiment config wiring also works
def test_baseline_vs_advanced_experiment_config():
    report = run_experiment("baseline_vs_advanced_rag")
    assert report["dataset"] == "rag_advanced_dev"
    assert report["winners"]["answer_correctness"] == "advanced"
