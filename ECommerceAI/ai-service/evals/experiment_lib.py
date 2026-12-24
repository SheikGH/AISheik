"""
Experiment helpers (Phase F).

An experiment config lists two or more variants.
Each variant is scored with the same dataset + evaluators, then averages are compared.
Default mode uses checked-in fixtures so no live LLM is required.
"""

# Cell 1: imports
import json
from pathlib import Path

from evals.dataset_loader import load_jsonl_dataset
from evals.evaluators.answer import (
    evaluate_answer_correctness,
    evaluate_answer_faithfulness,
    evaluate_source_attribution,
)
from evals.evaluators.context_relevance import evaluate_context_relevance
from evals.evaluators.retrieval import (
    evaluate_context_precision,
    evaluate_context_recall,
    evaluate_retrieval_relevance,
)
from evals.evaluators.route_match import evaluate_route_match
from evals.evaluators.router import evaluate_router_route
from evals.run_eval import average_for_key, result_to_dict

EXPERIMENTS_DIR = Path(__file__).resolve().parent / "experiments"
CONFIGS_DIR = EXPERIMENTS_DIR / "configs"
VARIANTS_DIR = EXPERIMENTS_DIR / "variants"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


# Cell 2: path helpers
def list_experiment_configs() -> list[str]:
    return sorted(path.stem for path in CONFIGS_DIR.glob("*.json"))


def load_experiment_config(name: str) -> dict:
    # Step 1: allow "routing_rules_vs_hybrid" or full file name
    file_name = name if name.endswith(".json") else f"{name}.json"
    path = CONFIGS_DIR / file_name
    if not path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {path}")

    # Step 2: load JSON
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)

    # Step 3: require the fields the runner needs
    for key in ("name", "dataset", "variants", "metric_keys"):
        if key not in config:
            raise ValueError(f"Experiment config {path.name} is missing '{key}'")
    if len(config["variants"]) < 2:
        raise ValueError(f"Experiment {config['name']} needs at least 2 variants")
    return config


def load_variant_fixture_map(file_name: str) -> dict[str, dict]:
    # Step 1: prefer experiment-specific variants/, then shared evals/fixtures/
    path = VARIANTS_DIR / file_name
    if not path.is_file():
        path = FIXTURES_DIR / file_name
    if not path.is_file():
        raise FileNotFoundError(
            f"Variant fixture not found in {VARIANTS_DIR.name}/ or {FIXTURES_DIR.name}/: {file_name}"
        )

    mapping: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            key = str(item.get("question") or item.get("scenario") or "").strip()
            if key:
                mapping[key] = item
    return mapping


# Cell 3: build a prediction for one example under one variant
def build_variant_prediction(example: dict, variant: dict) -> dict:
    settings = variant.get("settings") or {}
    mode = settings.get("prediction_mode") or "fixture"
    question = example.get("inputs", {}).get("question", "")

    # Step 1: rules-only routing can run without Ollama
    if mode == "rules_only":
        from app.graph.question_rules import classify_question

        return {"route": classify_question(question), "question": question}

    # Step 2: fixture mode reads a checked-in prediction file
    fixture_file = variant.get("fixture_file")
    if not fixture_file:
        raise ValueError(f"Variant '{variant.get('id')}' needs fixture_file or rules_only mode")
    fixtures = load_variant_fixture_map(fixture_file)
    prediction = fixtures.get(question)
    if prediction is None:
        raise KeyError(
            f"Missing fixture for question in {fixture_file}: {question}"
        )
    return prediction


# Cell 4: choose evaluators for the configured metric keys
def evaluators_for_keys(metric_keys: list[str]):
    mapping = {
        "answer_correctness": evaluate_answer_correctness,
        "answer_faithfulness": evaluate_answer_faithfulness,
        "source_attribution": evaluate_source_attribution,
        "retrieval_relevance": evaluate_retrieval_relevance,
        "context_precision": evaluate_context_precision,
        "context_recall": evaluate_context_recall,
        "context_relevance": evaluate_context_relevance,
        "router_route_accuracy": evaluate_router_route,
        "route_match": evaluate_route_match,
    }
    missing = [key for key in metric_keys if key not in mapping]
    if missing:
        raise ValueError(f"Unknown metric keys: {missing}")
    return [(key, mapping[key]) for key in metric_keys]


# Cell 5: score one variant across the whole dataset
def score_variant(config: dict, variant: dict) -> dict:
    examples = load_jsonl_dataset(config["dataset"])
    metric_keys = list(config["metric_keys"])
    evaluators = evaluators_for_keys(metric_keys)
    score_rows: list[dict] = []

    for example in examples:
        prediction = build_variant_prediction(example, variant)
        for _key, evaluator in evaluators:
            score_rows.append(result_to_dict(evaluator(example, prediction)))

    averages = {key: average_for_key(score_rows, key) for key in metric_keys}
    return {
        "variant_id": variant["id"],
        "label": variant.get("label") or variant["id"],
        "settings": variant.get("settings") or {},
        "example_count": len(examples),
        "averages": averages,
        "scores": score_rows,
    }


# Cell 6: compare all variants and pick a simple winner per metric
def run_experiment(config_name: str) -> dict:
    config = load_experiment_config(config_name)
    variant_reports = [score_variant(config, variant) for variant in config["variants"]]

    winners: dict[str, str | None] = {}
    for metric in config["metric_keys"]:
        best_id = None
        best_score = None
        for report in variant_reports:
            value = report["averages"].get(metric)
            if value is None:
                continue
            if best_score is None or value > best_score:
                best_score = value
                best_id = report["variant_id"]
        winners[metric] = best_id

    return {
        "name": config["name"],
        "description": config.get("description", ""),
        "dataset": config["dataset"],
        "compare": config.get("compare", ""),
        "metric_keys": config["metric_keys"],
        "variants": variant_reports,
        "winners": winners,
    }


# Cell 7: save a markdown + JSON report under experiments/results/
def save_experiment_report(report: dict) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = report["name"]
    json_path = RESULTS_DIR / f"{stem}.json"
    md_path = RESULTS_DIR / f"{stem}.md"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        f"# Experiment: {report['name']}",
        "",
        report.get("description") or "",
        "",
        f"- Dataset: `{report['dataset']}`",
        f"- Compare: `{report.get('compare', '')}`",
        "",
        "## Variant averages",
        "",
        "| Variant | " + " | ".join(report["metric_keys"]) + " |",
        "|---| " + " | ".join(["---"] * len(report["metric_keys"])) + " |",
    ]
    for variant in report["variants"]:
        cells = []
        for key in report["metric_keys"]:
            value = variant["averages"].get(key)
            cells.append("n/a" if value is None else f"{value:.3f}")
        lines.append(f"| {variant['variant_id']} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Winners (highest average)", ""])
    for metric, winner in report["winners"].items():
        lines.append(f"- `{metric}`: `{winner or 'n/a'}`")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Scores are heuristic unless marked otherwise.",
            "- LLM-as-a-judge is not used as ground truth.",
            "- Fixture experiments do not change production prompts/models until you deliberately apply a winner.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
