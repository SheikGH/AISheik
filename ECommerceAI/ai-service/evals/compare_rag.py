"""
Compare Baseline RAG vs Advanced RAG (Step 5).

Profiles:
  - baseline: vector-only retrieval (no rewrite, no hybrid BM25, no rerank)
  - advanced: query rewrite + hybrid BM25 + rerank (current defaults)

Modes:
  - fixtures (default): score checked-in predictions — no Ollama/Chroma needed
  - live: call the real retrieval + grounded answer path with each profile

Examples (from ai-service/):
  python -m evals.compare_rag
  python -m evals.compare_rag --live
  python -m evals.compare_rag --upload

LangSmith upload is optional and only runs when tracing + API key are configured.
Never put real customer secrets into datasets or uploaded traces.
"""

# Cell 1: imports
import argparse
import json
from pathlib import Path

from evals.dataset_loader import DATASETS_DIR, load_jsonl_dataset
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
from evals.run_eval import average_for_key, maybe_upload_dataset, result_to_dict

DATASET_NAME = "rag_advanced_dev"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
RESULTS_DIR = Path(__file__).resolve().parent / "experiments" / "results"

# Retrieval profiles used for the baseline vs advanced comparison
RAG_PROFILES = {
    "baseline": {
        "label": "Baseline RAG (vector only)",
        "rewrite_query": False,
        "use_hybrid": False,
        "use_rerank": False,
        "fixture_file": "rag_advanced_baseline_predictions.jsonl",
    },
    "advanced": {
        "label": "Advanced RAG (rewrite + hybrid + rerank)",
        "rewrite_query": True,
        "use_hybrid": True,
        "use_rerank": True,
        "fixture_file": "rag_advanced_predictions.jsonl",
    },
}

METRIC_KEYS = [
    "retrieval_relevance",
    "context_precision",
    "context_recall",
    "context_relevance",
    "answer_faithfulness",
    "answer_correctness",
    "source_attribution",
]


# Cell 2: load fixture predictions keyed by question
def load_fixture_map(file_name: str) -> dict[str, dict]:
    path = FIXTURES_DIR / file_name
    mapping: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            key = str(item.get("question", "")).strip()
            if key:
                mapping[key] = item
    return mapping


# Cell 3: live prediction for one profile
def live_rag_prediction(question: str, profile: dict) -> dict:
    import asyncio

    from app.services.rag_chain import answer_question

    result = asyncio.run(
        answer_question(
            question,
            conversation_id="rag-eval",
            rewrite_query=profile["rewrite_query"],
            use_hybrid=profile["use_hybrid"],
            use_rerank=profile["use_rerank"],
        )
    )

    # Prefer full retrieved chunk text for faithfulness / context relevance
    retrieved = result.get("retrieved_sources") or []
    context_bits = [item.get("content") or item.get("excerpt", "") for item in retrieved]
    if not context_bits:
        context_bits = [item.get("excerpt", "") for item in result.get("sources") or []]

    return {
        "question": question,
        "answer": result.get("answer", ""),
        "sources": result.get("sources") or [],
        "retrieved_sources": retrieved,
        "context_text": "\n".join(context_bits),
        "profile": "live",
    }


# Cell 4: score one profile across the advanced dataset
def score_profile(profile_id: str, *, use_live: bool) -> dict:
    profile = RAG_PROFILES[profile_id]
    examples = load_jsonl_dataset(DATASET_NAME)
    fixtures = {} if use_live else load_fixture_map(profile["fixture_file"])
    score_rows: list[dict] = []
    by_case_type: dict[str, list[dict]] = {}
    human_review: list[str] = []

    for example in examples:
        question = example["inputs"]["question"]
        case_type = example.get("metadata", {}).get("case_type", "unknown")

        if use_live:
            prediction = live_rag_prediction(question, profile)
        else:
            prediction = fixtures.get(question)
            if prediction is None:
                raise KeyError(f"Missing {profile_id} fixture for question: {question}")

        for evaluator in (
            evaluate_retrieval_relevance,
            evaluate_context_precision,
            evaluate_context_recall,
            evaluate_context_relevance,
            evaluate_answer_faithfulness,
            evaluate_answer_correctness,
            evaluate_source_attribution,
        ):
            row = result_to_dict(evaluator(example, prediction))
            row["case_type"] = case_type
            row["question"] = question
            score_rows.append(row)
            by_case_type.setdefault(case_type, []).append(row)

        if example.get("metadata", {}).get("requires_human_review"):
            human_review.append(question)

    case_averages = {}
    for case_type, rows in by_case_type.items():
        case_averages[case_type] = {
            key: average_for_key(rows, key) for key in METRIC_KEYS
        }

    return {
        "profile_id": profile_id,
        "label": profile["label"],
        "settings": {
            "rewrite_query": profile["rewrite_query"],
            "use_hybrid": profile["use_hybrid"],
            "use_rerank": profile["use_rerank"],
        },
        "example_count": len(examples),
        "scores": score_rows,
        "averages": {key: average_for_key(score_rows, key) for key in METRIC_KEYS},
        "averages_by_case_type": case_averages,
        "human_review_questions": human_review,
        "mode": "live" if use_live else "fixtures",
    }


# Cell 5: pick the higher-scoring profile per metric
def pick_winners(baseline: dict, advanced: dict) -> dict[str, str | None]:
    winners: dict[str, str | None] = {}
    for key in METRIC_KEYS:
        base = baseline["averages"].get(key)
        adv = advanced["averages"].get(key)
        if base is None and adv is None:
            winners[key] = None
        elif adv is None or (base is not None and base > adv):
            winners[key] = "baseline"
        elif base is None or adv > base:
            winners[key] = "advanced"
        else:
            winners[key] = "tie"
    return winners


# Cell 6: run the full comparison
def run_comparison(*, use_live: bool = False) -> dict:
    baseline = score_profile("baseline", use_live=use_live)
    advanced = score_profile("advanced", use_live=use_live)
    return {
        "name": "baseline_vs_advanced_rag",
        "description": "Compare vector-only baseline RAG with Advanced RAG (rewrite + hybrid + rerank).",
        "dataset": DATASET_NAME,
        "mode": "live" if use_live else "fixtures",
        "variants": [baseline, advanced],
        "winners": pick_winners(baseline, advanced),
        "metric_keys": METRIC_KEYS,
    }


# Cell 7: save JSON + markdown under experiments/results/
def save_comparison_report(report: dict) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "baseline_vs_advanced_rag.json"
    md_path = RESULTS_DIR / "baseline_vs_advanced_rag.md"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        f"# Experiment: {report['name']}",
        "",
        report.get("description") or "",
        "",
        f"- Dataset: `{report['dataset']}`",
        f"- Mode: `{report['mode']}`",
        "",
        "## Variant averages",
        "",
        "| Variant | " + " | ".join(METRIC_KEYS) + " |",
        "|---| " + " | ".join(["---"] * len(METRIC_KEYS)) + " |",
    ]
    for variant in report["variants"]:
        cells = []
        for key in METRIC_KEYS:
            value = variant["averages"].get(key)
            cells.append("n/a" if value is None else f"{value:.3f}")
        lines.append(f"| {variant['profile_id']} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Winners (highest average)", ""])
    for metric, winner in report["winners"].items():
        lines.append(f"- `{metric}`: `{winner or 'n/a'}`")

    lines.extend(
        [
            "",
            "## Case-type averages (Advanced)",
            "",
        ]
    )
    advanced = next(item for item in report["variants"] if item["profile_id"] == "advanced")
    for case_type, averages in sorted(advanced.get("averages_by_case_type", {}).items()):
        pretty = ", ".join(
            f"{key}={value:.3f}" if value is not None else f"{key}=n/a"
            for key, value in averages.items()
        )
        lines.append(f"- `{case_type}`: {pretty}")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Scores are heuristic checks against human references — not perfect ground truth.",
            "- Fixture mode is for CI/learning; use `--live` for current model/index measurements.",
            "- Do not upload real customer documents to LangSmith.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


# Cell 8: print a short console summary
def print_comparison(report: dict) -> None:
    print(f"\n=== {report['name']} ({report['mode']}) ===")
    print(f"Dataset: {report['dataset']}")
    for variant in report["variants"]:
        print(f"\n{variant['label']} [{variant['profile_id']}]")
        for key, value in variant["averages"].items():
            print(f"  - {key}: {'n/a' if value is None else f'{value:.3f}'}")
    print("\nWinners:")
    for key, winner in report["winners"].items():
        print(f"  - {key}: {winner}")


# Cell 9: CLI
def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Baseline RAG vs Advanced RAG")
    parser.add_argument(
        "--live",
        action="store_true",
        help="call live retrieval + grounded answers for each profile",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="optionally upload rag_advanced_dev to LangSmith when tracing is configured",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="write JSON/Markdown under evals/experiments/results/ (default on)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="do not write result files",
    )
    args = parser.parse_args()

    if args.upload:
        uploaded = maybe_upload_dataset(DATASET_NAME, load_jsonl_dataset(DATASET_NAME))
        print(f"LangSmith upload {DATASET_NAME}: {uploaded or 'skipped (tracing disabled)'}")

    report = run_comparison(use_live=args.live)
    print_comparison(report)

    if not args.no_save:
        json_path, md_path = save_comparison_report(report)
        print(f"\nSaved: {json_path}")
        print(f"Saved: {md_path}")

    print(f"Datasets folder: {DATASETS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
