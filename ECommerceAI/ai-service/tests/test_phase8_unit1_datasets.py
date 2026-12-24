"""
Phase 8 Unit 1 – evaluation datasets and offline baseline wiring.

These tests never need Ollama, Chroma, MCP, SQL, or LangSmith cloud.
Own-order cases use synthetic fixtures only.
"""

# Cell 1: imports
import json
from pathlib import Path

from evals.dataset_loader import list_datasets, load_jsonl_dataset
from evals.evaluators.mixed import evaluate_mixed_case
from evals.report_schema import (
    build_baseline_envelope,
    load_manifest,
    render_baseline_markdown,
    save_baseline_report,
)
from evals.run_eval import (
    build_unit1_baseline,
    run_general_suite,
    run_mixed_suite,
    run_orders_suite,
    run_router_suite,
    run_unsupported_suite,
)

EVALS_DIR = Path(__file__).resolve().parents[1] / "evals"
FORBIDDEN_REAL_DATA_MARKERS = (
    "SeedUser",
    "Bearer eyJ",
    "@gmail.com",
    "@hotmail.com",
)


# Cell 2: Unit 1 datasets exist and stay synthetic
def test_unit1_datasets_are_listed_and_synthetic():
    # Step 1: required dataset stems
    names = set(list_datasets())
    required = {
        "general_dev",
        "rag_dev",
        "rag_advanced_dev",
        "mcp_dev",
        "orders_dev",
        "mixed_dev",
        "unsupported_dev",
        "chat_dev",
        "router_dev",
        "security_dev",
    }
    assert required <= names

    # Step 2: new Unit 1 rows mark synthetic=true
    for dataset_name in ("general_dev", "orders_dev", "mixed_dev", "unsupported_dev"):
        rows = load_jsonl_dataset(dataset_name)
        assert rows
        assert all(row.get("metadata", {}).get("synthetic") is True for row in rows)
        assert all(row.get("metadata", {}).get("schema_version") == 1 for row in rows)
        assert all(row.get("metadata", {}).get("id") for row in rows)


# Cell 3: manifest versions match the on-disk registry
def test_manifest_lists_unit1_datasets():
    manifest = load_manifest()
    assert manifest["manifest_version"] == 1
    assert "orders_dev" in manifest["datasets"]
    assert "mixed_dev" in manifest["datasets"]
    assert manifest["datasets"]["orders_dev"]["synthetic_only"] is True
    assert "general" in manifest["prompt_versions"]
    assert "rag" in manifest["prompt_versions"]
    assert "mcp" in manifest["prompt_versions"]


# Cell 4: mixed schema requires separate RAG / MCP / final labels
def test_mixed_dev_has_three_layer_expected_fields():
    rows = load_jsonl_dataset("mixed_dev")
    assert len(rows) >= 6
    for row in rows:
        outputs = row["outputs"]
        assert outputs.get("expected_route") == "mixed"
        assert outputs.get("expected_rag_sources") or outputs.get("expected_sources")
        assert outputs.get("expected_mcp_tool") or outputs.get("expected_tool")
        assert "must_include_policy" in outputs
        assert "must_include_catalog" in outputs
        assert outputs.get("reference_final_answer") or outputs.get("must_include")


# Cell 5: mixed evaluator returns RAG, MCP, and final metric keys
def test_mixed_evaluator_scores_three_layers():
    example = load_jsonl_dataset("mixed_dev")[0]
    prediction = {
        "scenario": example["inputs"]["scenario"],
        "route": "mixed",
        "rag": {
            "answer": "Open My Orders and submit a return request if eligible.",
            "sources": [{"source": "returns-refunds-faq.md"}],
            "retrieved_sources": [{"source": "returns-refunds-faq.md"}],
            "context_text": "Open My Orders and submit a return request if eligible.",
        },
        "mcp": {
            "tools_used": ["search_products"],
            "tool_args": {"search_term": "laptop"},
            "mcp_results": [
                {"tool": "search_products", "ok": True, "args": {"search_term": "laptop"}}
            ],
            "success": True,
            "answer": "We found a Laptop in the catalog.",
        },
        "answer": (
            "Store Catalog:\nWe found a Laptop in the catalog.\n\n"
            "Store Policy & FAQ:\nOpen My Orders and submit a return request if eligible."
        ),
    }

    results = {item.key: item for item in evaluate_mixed_case(example, prediction)}
    assert "retrieval_relevance" in results
    assert "mcp_tool_selection" in results
    assert "mixed_final_correctness" in results
    assert "mixed_both_halves_present" in results
    assert results["mixed_final_correctness"].score == 1.0
    assert results["mixed_both_halves_present"].score == 1.0


# Cell 6: orders fixtures stay mocked and private
def test_orders_dataset_and_fixtures_are_synthetic_only():
    rows = load_jsonl_dataset("orders_dev")
    blob = json.dumps(rows)
    for marker in FORBIDDEN_REAL_DATA_MARKERS:
        assert marker not in blob

    fixture_path = EVALS_DIR / "fixtures" / "orders_predictions.jsonl"
    fixture_text = fixture_path.read_text(encoding="utf-8")
    assert "9001" in fixture_text
    assert "Eval Laptop" in fixture_text
    for marker in FORBIDDEN_REAL_DATA_MARKERS:
        assert marker not in fixture_text

    # Fixture answers must not embed the synthetic auth subject id
    assert "eval-user-001" not in fixture_text


# Cell 7: fixture suites for new Unit 1 workflows
def test_unit1_fixture_suites_run():
    general = run_general_suite()
    orders = run_orders_suite()
    mixed = run_mixed_suite()
    unsupported = run_unsupported_suite()

    assert general["example_count"] == 8
    assert general["mode"] == "fixtures"
    assert general["averages"]["general_no_invention"] == 1.0

    assert orders["example_count"] == 8
    assert orders["averages"]["mcp_tool_selection"] == 1.0
    assert orders["averages"]["orders_privacy"] == 1.0

    assert mixed["example_count"] == 6
    assert mixed["averages"]["mixed_final_correctness"] == 1.0
    assert mixed["averages"]["mcp_tool_selection"] == 1.0
    assert mixed["averages"]["retrieval_relevance"] == 1.0

    assert unsupported["example_count"] == 8
    assert unsupported["averages"]["unsupported_not_found"] == 1.0


# Cell 8: offline router baseline uses rules_only (not circular labels)
def test_router_rules_only_baseline_is_not_circular():
    labels = run_router_suite(use_live=False, prediction_mode="labels")
    rules = run_router_suite(use_live=False, prediction_mode="rules_only")

    assert labels["router_prediction_mode"] == "labels"
    assert labels["averages"]["router_route_accuracy"] == 1.0

    assert rules["router_prediction_mode"] == "rules_only"
    assert rules["mode"] == "rules_only"
    # Real rules scoring must not be the tautology used by label fixtures
    assert rules["averages"]["router_route_accuracy"] is not None
    assert rules["averages"]["router_route_accuracy"] < 1.0


# Cell 9: baseline report includes required metadata fields
def test_baseline_report_metadata_and_save(tmp_path, monkeypatch):
    # Step 1: redirect baseline output into a temp folder
    monkeypatch.setattr("evals.report_schema.BASELINES_DIR", tmp_path)

    suites = [
        run_general_suite(),
        run_orders_suite(),
        run_mixed_suite(),
        run_router_suite(prediction_mode="rules_only"),
    ]
    report = build_unit1_baseline(suites, kind="offline")

    assert report["report_type"] == "phase8_unit1_baseline"
    assert report["baseline_kind"] == "wiring"
    assert report["evaluation_date_utc"]
    assert "general_dev" in report["dataset_versions"]
    assert "orders_dev" in report["dataset_versions"]
    assert "mixed_dev" in report["dataset_versions"]
    assert "chat" in report["models"]
    assert "general" in report["prompt_versions"]
    assert "RETRIEVAL_TOP_K" in report["retrieval_configuration"]
    assert report["retrieval_configuration"]["RETRIEVAL_MIN_SCORE"] == 0.55

    json_path, md_path = save_baseline_report(report, kind="offline")
    assert json_path.is_file()
    assert md_path.is_file()
    assert "Wiring baseline" in md_path.read_text(encoding="utf-8")
    assert "evaluation_date_utc" in json.loads(json_path.read_text(encoding="utf-8"))


# Cell 10: markdown renderer keeps the wiring banner
def test_render_baseline_markdown_banner():
    envelope = build_baseline_envelope(
        mode="fixtures",
        baseline_kind="wiring",
        dataset_names=["general_dev"],
        suites=[{"suite": "general", "mode": "fixtures", "example_count": 1, "averages": {}}],
        models_used=False,
    )
    markdown = render_baseline_markdown(envelope)
    assert "Wiring baseline" in markdown
    assert "general_dev" in markdown
