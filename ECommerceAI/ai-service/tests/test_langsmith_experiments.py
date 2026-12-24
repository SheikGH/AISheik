"""
Experiment configs and comparison runner (Phase F).

No Ollama / LangSmith cloud required.
"""

# Cell 1: imports
from evals.dataset_loader import load_jsonl_dataset
from evals.experiment_lib import (
    list_experiment_configs,
    load_experiment_config,
    run_experiment,
    save_experiment_report,
)
from evals.evaluators.route_match import evaluate_route_match


# Cell 2: chat_dev dataset covers the representative categories
def test_chat_dev_dataset_has_representative_categories():
    rows = load_jsonl_dataset("chat_dev")
    categories = {row["metadata"]["category"] for row in rows}
    assert {"general", "rag", "mcp", "mixed", "unsupported", "error"} <= categories
    assert len(rows) >= 8


# Cell 3: experiment configs load and list
def test_experiment_configs_are_discoverable():
    names = list_experiment_configs()
    assert "prompt_general_v1_vs_v2" in names
    assert "model_answer_styles" in names
    assert "routing_rules_vs_hybrid" in names

    routing = load_experiment_config("routing_rules_vs_hybrid")
    assert routing["dataset"] == "router_dev"
    assert len(routing["variants"]) == 2


# Cell 4: route_match evaluator
def test_route_match_evaluator():
    example = {"outputs": {"expected_route": "rag"}, "metadata": {}}
    assert evaluate_route_match(example, {"route": "rag"}).score == 1.0
    assert evaluate_route_match(example, {"route": "mcp"}).score == 0.0


# Cell 5: routing experiment shows hybrid beating rules-only on ambiguous labels
def test_routing_experiment_comparison():
    report = run_experiment("routing_rules_vs_hybrid")

    by_id = {item["variant_id"]: item for item in report["variants"]}
    assert by_id["rules_only"]["averages"]["router_route_accuracy"] < 1.0
    assert by_id["hybrid_fixture"]["averages"]["router_route_accuracy"] == 1.0
    assert report["winners"]["router_route_accuracy"] == "hybrid_fixture"


# Cell 6: prompt experiment prefers the stricter fixture answers
def test_prompt_experiment_prefers_v1_on_correctness():
    report = run_experiment("prompt_general_v1_vs_v2")
    by_id = {item["variant_id"]: item for item in report["variants"]}

    assert by_id["prompt_v1_strict"]["averages"]["answer_correctness"] > (
        by_id["prompt_v2_brief"]["averages"]["answer_correctness"]
    )
    assert report["winners"]["answer_correctness"] == "prompt_v1_strict"


# Cell 7: model experiment prefers the fuller llama-style answers
def test_model_experiment_prefers_llama_fixture():
    report = run_experiment("model_answer_styles")
    by_id = {item["variant_id"]: item for item in report["variants"]}

    assert by_id["model_llama32_fixture"]["averages"]["answer_correctness"] > (
        by_id["model_concise_fixture"]["averages"]["answer_correctness"]
    )
    assert report["winners"]["answer_correctness"] == "model_llama32_fixture"


# Cell 8: reports are written under experiments/results
def test_save_experiment_report(tmp_path, monkeypatch):
    # Step 1: redirect results folder into a temp directory
    import evals.experiment_lib as experiment_lib

    monkeypatch.setattr(experiment_lib, "RESULTS_DIR", tmp_path)

    # Step 2: run and save
    report = run_experiment("routing_rules_vs_hybrid")
    json_path, md_path = save_experiment_report(report)

    # Step 3: both files exist and mention the experiment name
    assert json_path.is_file()
    assert md_path.is_file()
    assert "routing_rules_vs_hybrid" in md_path.read_text(encoding="utf-8")


# Cell 9: missing experiment config fails clearly
def test_missing_experiment_config_raises():
    try:
        load_experiment_config("does_not_exist")
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass
