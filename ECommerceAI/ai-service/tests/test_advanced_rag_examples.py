"""
Before/after Advanced RAG examples (Step 6).

These tests lock in the documented learning fixtures so the docs stay honest.
No Ollama or Chroma required.
"""

# Cell 1: imports
import json
from pathlib import Path

from evals.compare_rag import run_comparison
from evals.dataset_loader import load_jsonl_dataset

FIXTURES = Path(__file__).resolve().parents[1] / "evals" / "fixtures"


# Cell 2: load one fixture file as question -> prediction
def load_predictions(file_name: str) -> dict[str, dict]:
    mapping = {}
    with (FIXTURES / file_name).open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            mapping[item["question"]] = item
    return mapping


# Cell 3: Example A — chatty shipping question
def test_before_after_chatty_shipping_question():
    # Step 1: load baseline and advanced fixture answers
    baseline = load_predictions("rag_advanced_baseline_predictions.jsonl")
    advanced = load_predictions("rag_advanced_predictions.jsonl")
    question = "hey, how long will my package take to arrive??"

    # Step 2: baseline misses; advanced finds shipping FAQ
    assert baseline[question]["sources"] == []
    assert "could not find" in baseline[question]["answer"].lower()
    assert advanced[question]["sources"][0]["source"] == "shipping-faq.md"
    assert "3 to 5" in advanced[question]["answer"]


# Cell 4: Example B — exact Forgot Password keywords
def test_before_after_forgot_password_keywords():
    baseline = load_predictions("rag_advanced_baseline_predictions.jsonl")
    advanced = load_predictions("rag_advanced_predictions.jsonl")
    question = "Forgot Password link not working — where is it?"

    assert baseline[question]["sources"] == []
    assert advanced[question]["sources"][0]["source"] == "account-faq.md"
    assert "Forgot Password" in advanced[question]["answer"]


# Cell 5: Example C — similar but irrelevant pizza + shipping
def test_before_after_similar_irrelevant_pizza():
    baseline = load_predictions("rag_advanced_baseline_predictions.jsonl")
    advanced = load_predictions("rag_advanced_predictions.jsonl")
    question = "Do you deliver pizza with express shipping?"

    # Baseline wrongly answers from shipping FAQ; advanced correctly says not found
    assert baseline[question]["sources"][0]["source"] == "shipping-faq.md"
    assert "could not find" in advanced[question]["answer"].lower()
    assert advanced[question]["sources"] == []


# Cell 6: Example D — multi-document track + return
def test_before_after_multi_document_track_and_return():
    baseline = load_predictions("rag_advanced_baseline_predictions.jsonl")
    advanced = load_predictions("rag_advanced_predictions.jsonl")
    question = "How do I track my order and how do I start a return?"

    baseline_sources = {item["source"] for item in baseline[question]["sources"]}
    advanced_sources = {item["source"] for item in advanced[question]["sources"]}

    assert baseline_sources == {"orders-faq.md"}
    assert advanced_sources == {"orders-faq.md", "returns-refunds-faq.md"}


# Cell 7: documented dataset case types still exist
def test_advanced_dataset_case_types_match_docs():
    rows = load_jsonl_dataset("rag_advanced_dev")
    case_types = {row["metadata"]["case_type"] for row in rows}
    assert case_types >= {
        "direct_factual",
        "multi_chunk",
        "no_answer",
        "ambiguous",
        "similar_irrelevant",
    }


# Cell 8: comparison report still prefers advanced overall
def test_documented_comparison_prefers_advanced():
    report = run_comparison(use_live=False)
    assert report["winners"]["answer_correctness"] == "advanced"
    assert report["winners"]["retrieval_relevance"] == "advanced"
