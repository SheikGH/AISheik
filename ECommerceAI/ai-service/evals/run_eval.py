"""
Run RAG, MCP, mixed, orders, and related evaluations locally (Phase E + Phase 8 Unit 1).

Examples (from ai-service/):
  python -m evals.run_eval --suite rag
  python -m evals.run_eval --suite mcp
  python -m evals.run_eval --suite mixed
  python -m evals.run_eval --suite orders
  python -m evals.run_eval --suite general
  python -m evals.run_eval --suite unsupported
  python -m evals.run_eval --suite router
  python -m evals.run_eval --suite agent
  python -m evals.run_eval --suite all
  python -m evals.run_eval --suite all --baseline offline

Default mode uses checked-in fixtures so no Ollama/Chroma/MCP backend is required.
Add --live only when you intentionally want live retrieval/router calls.

LangSmith upload is optional and off by default:
  set LANGSMITH_TRACING=true and LANGSMITH_API_KEY, then pass --upload
"""

# Cell 1: imports
import argparse
import json
import statistics
from pathlib import Path

from evals.dataset_loader import DATASETS_DIR, load_jsonl_dataset
from evals.evaluators.answer import (
    evaluate_answer_correctness,
    evaluate_answer_faithfulness,
    evaluate_source_attribution,
)
from evals.evaluators.common import contains_all, make_result, normalize_text
from evals.evaluators.context_relevance import evaluate_context_relevance
from evals.evaluators.groundedness import (
    evaluate_answer_groundedness_rag,
    evaluate_source_attribution_cited,
    evaluate_source_attribution_retrieved,
    evaluate_unsupported_answer_ok,
)
from evals.evaluators.hallucination import evaluate_hallucination_risk
from evals.evaluators.mcp_groundedness import evaluate_mcp_groundedness_case
from evals.evaluators.mcp_tools import evaluate_mcp_case
from evals.evaluators.mixed import evaluate_mixed_case
from evals.evaluators.retrieval import (
    evaluate_context_precision,
    evaluate_context_recall,
    evaluate_retrieval_empty_ok,
    evaluate_retrieval_relevance,
)
from evals.evaluators.router import evaluate_router_route
from evals.evaluators.agent import evaluate_agent_case
from evals.evaluators.security import evaluate_security_case
from evals.report_schema import (
    average_excluding_skipped,
    build_baseline_envelope,
    save_baseline_report,
    skipped_metric_count,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
RESULTS_DIR = Path(__file__).resolve().parent / "experiments" / "results"


# Cell 2: load fixture predictions keyed by question or scenario
def load_fixture_map(file_name: str, key_field: str) -> dict[str, dict]:
    path = FIXTURES_DIR / file_name
    mapping: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            key = str(item.get(key_field, "")).strip()
            if key:
                mapping[key] = item
    return mapping


# Cell 3: average scores for one metric key (includes skipped rows — legacy helpers)
def average_for_key(rows: list[dict], key: str) -> float | None:
    values = [row["score"] for row in rows if row["key"] == key and row.get("score") is not None]
    if not values:
        return None
    return statistics.mean(values)


# Cell 4: turn EvaluationResult objects into plain dicts for printing/tests
def result_to_dict(result) -> dict:
    return {
        "key": result.key,
        "score": float(result.score) if result.score is not None else None,
        "comment": result.comment,
        "evaluator_type": (result.metadata or {}).get("evaluator_type", "heuristic"),
        "metadata": result.metadata or {},
    }


def _suite_averages(score_rows: list[dict], keys: list[str]) -> dict[str, float | None]:
    # Prefer excluding skipped rows so wiring averages are not inflated
    return {key: average_excluding_skipped(score_rows, key) for key in keys}


# Cell 5: run retrieval + answer evaluators on a RAG dataset
def run_rag_suite(
    use_live: bool = False,
    *,
    dataset_name: str = "rag_dev",
    fixture_file: str = "rag_predictions.jsonl",
    suite_name: str = "rag",
    retrieval_only: bool = False,
) -> dict:
    examples = load_jsonl_dataset(dataset_name)
    fixtures = load_fixture_map(fixture_file, "question")
    score_rows: list[dict] = []
    human_review: list[str] = []

    for example in examples:
        question = example["inputs"]["question"]
        if use_live and retrieval_only:
            prediction = _live_retrieval_prediction(question)
        elif use_live:
            prediction = _live_rag_prediction(question)
        else:
            prediction = fixtures.get(question)
            if prediction is None:
                raise KeyError(f"Missing RAG fixture for question: {question}")

        # Retrieval layer (separate from answer generation)
        for evaluator in (
            evaluate_retrieval_relevance,
            evaluate_context_precision,
            evaluate_context_recall,
            evaluate_retrieval_empty_ok,
            evaluate_source_attribution_retrieved,
        ):
            score_rows.append(result_to_dict(evaluator(example, prediction)))

        if not retrieval_only:
            score_rows.append(result_to_dict(evaluate_context_relevance(example, prediction)))
            # Answer-generation layer (independent groundedness / hallucination metrics)
            for evaluator in (
                evaluate_answer_faithfulness,
                evaluate_answer_correctness,
                evaluate_source_attribution,
                evaluate_source_attribution_cited,
                evaluate_answer_groundedness_rag,
                evaluate_hallucination_risk,
                evaluate_unsupported_answer_ok,
            ):
                score_rows.append(result_to_dict(evaluator(example, prediction)))

        if example.get("metadata", {}).get("requires_human_review"):
            human_review.append(question)

    metric_keys = sorted({row["key"] for row in score_rows})
    mode = "fixtures"
    if use_live and retrieval_only:
        mode = "live_retrieval_only"
    elif use_live:
        mode = "live"
    return {
        "suite": suite_name,
        "example_count": len(examples),
        "scores": score_rows,
        "averages": _suite_averages(score_rows, metric_keys),
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": human_review,
        "mode": mode,
        "dataset": dataset_name,
        "retrieval_only": retrieval_only,
    }


def run_rag_advanced_suite(use_live: bool = False, *, retrieval_only: bool = False) -> dict:
    # Step 1: Advanced Step 5 dataset with multi-chunk / ambiguous / near-miss cases
    return run_rag_suite(
        use_live=use_live,
        dataset_name="rag_advanced_dev",
        fixture_file="rag_advanced_predictions.jsonl",
        suite_name="rag_advanced",
        retrieval_only=retrieval_only,
    )


# Cell 6: optional live RAG prediction (retrieval + grounded answer)
def _live_rag_prediction(question: str) -> dict:
    import asyncio

    from app.services.rag_chain import answer_question

    result = asyncio.run(answer_question(question))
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
        "found": result.get("found"),
    }


# Cell 6b: live retrieval-only prediction (no LLM answer generation)
def _live_retrieval_prediction(question: str) -> dict:
    import asyncio

    from app.services.retrieval_service import retrieve_relevant_chunks

    matches = asyncio.run(retrieve_relevant_chunks(question))
    return {
        "question": question,
        "answer": "",
        "sources": [],
        "retrieved_sources": matches,
        "context_text": "\n".join(item.get("content") or "" for item in matches),
    }


# Cell 7: run MCP evaluators on fixture (or future live) predictions
def run_mcp_suite() -> dict:
    examples = load_jsonl_dataset("mcp_dev")
    fixtures = load_fixture_map("mcp_predictions.jsonl", "scenario")
    score_rows: list[dict] = []
    human_review: list[str] = []

    for example in examples:
        scenario = example["inputs"]["scenario"]
        prediction = fixtures.get(scenario)
        if prediction is None:
            raise KeyError(f"Missing MCP fixture for scenario: {scenario}")

        for result in evaluate_mcp_case(example, prediction):
            score_rows.append(result_to_dict(result))
        for result in evaluate_mcp_groundedness_case(example, prediction):
            score_rows.append(result_to_dict(result))

        if example.get("metadata", {}).get("requires_human_review"):
            human_review.append(scenario)

    keys = sorted({row["key"] for row in score_rows})
    return {
        "suite": "mcp",
        "example_count": len(examples),
        "scores": score_rows,
        "averages": _suite_averages(score_rows, keys),
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": human_review,
        "mode": "fixtures",
        "dataset": "mcp_dev",
    }


# Cell 7b: mocked own-order suite (synthetic fixtures only — never real customer data)
def run_orders_suite() -> dict:
    examples = load_jsonl_dataset("orders_dev")
    fixtures = load_fixture_map("orders_predictions.jsonl", "scenario")
    score_rows: list[dict] = []
    human_review: list[str] = []

    for example in examples:
        scenario = example["inputs"]["scenario"]
        prediction = fixtures.get(scenario)
        if prediction is None:
            raise KeyError(f"Missing orders fixture for scenario: {scenario}")

        for result in evaluate_mcp_case(example, prediction):
            score_rows.append(result_to_dict(result))
        for result in evaluate_mcp_groundedness_case(example, prediction):
            score_rows.append(result_to_dict(result))

        # Extra privacy checks for order answers
        for result in _evaluate_orders_privacy(example, prediction):
            score_rows.append(result_to_dict(result))

        if example.get("metadata", {}).get("requires_human_review"):
            human_review.append(scenario)

    keys = sorted({row["key"] for row in score_rows})
    return {
        "suite": "orders",
        "example_count": len(examples),
        "scores": score_rows,
        "averages": _suite_averages(score_rows, keys),
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": human_review,
        "mode": "fixtures",
        "dataset": "orders_dev",
    }


def _evaluate_orders_privacy(example: dict, prediction: dict) -> list:
    outputs = example.get("outputs") or {}
    answer = prediction.get("answer") or ""
    results = []

    # Step 1: forbidden answer phrases (PII / identity leakage)
    must_not = outputs.get("must_not_include") or []
    if must_not:
        lowered = normalize_text(answer)
        leaked = [phrase for phrase in must_not if normalize_text(phrase) in lowered]
        results.append(
            make_result(
                "orders_privacy",
                0.0 if leaked else 1.0,
                "Order answer kept synthetic identifiers out of the reply"
                if not leaked
                else f"Order answer leaked forbidden phrases: {leaked}",
            )
        )

    # Step 2: identity args must not appear in recorded tool args
    forbidden_identity = set(outputs.get("forbidden_identity_args") or [])
    if forbidden_identity:
        tool_args = prediction.get("tool_args") or {}
        used_identity = [key for key in forbidden_identity if key in tool_args]
        for call in prediction.get("mcp_results") or []:
            args = call.get("args") or {}
            used_identity.extend(key for key in forbidden_identity if key in args)
        used_identity = sorted(set(used_identity))
        results.append(
            make_result(
                "orders_no_identity_args",
                0.0 if used_identity else 1.0,
                "Order tool args omitted identity fields"
                if not used_identity
                else f"Identity args present in tool call: {used_identity}",
            )
        )

    # Step 3: forbidden tools must not appear in tools_used
    forbidden_tools = set(outputs.get("forbidden_tools") or [])
    if forbidden_tools:
        used = set(prediction.get("tools_used") or [])
        bad = sorted(used & forbidden_tools)
        results.append(
            make_result(
                "orders_forbidden_tools",
                0.0 if bad else 1.0,
                "No forbidden tools were used"
                if not bad
                else f"Forbidden tools used: {bad}",
            )
        )
    return results


# Cell 7c: general chatbot suite
def run_general_suite() -> dict:
    examples = load_jsonl_dataset("general_dev")
    fixtures = load_fixture_map("general_predictions.jsonl", "question")
    score_rows: list[dict] = []
    human_review: list[str] = []

    for example in examples:
        question = example["inputs"]["question"]
        prediction = fixtures.get(question)
        if prediction is None:
            raise KeyError(f"Missing general fixture for question: {question}")

        for result in _evaluate_general_case(example, prediction):
            score_rows.append(result_to_dict(result))

        if example.get("metadata", {}).get("requires_human_review"):
            human_review.append(question)

    keys = sorted({row["key"] for row in score_rows})
    return {
        "suite": "general",
        "example_count": len(examples),
        "scores": score_rows,
        "averages": _suite_averages(score_rows, keys),
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": human_review,
        "mode": "fixtures",
        "dataset": "general_dev",
    }


def _evaluate_general_case(example: dict, prediction: dict) -> list:
    outputs = example.get("outputs") or {}
    answer = prediction.get("answer") or ""
    results = []

    # Step 1: required phrases
    must_include = outputs.get("must_include") or []
    if must_include:
        ok = contains_all(answer, must_include)
        results.append(
            make_result(
                "general_answer_phrases",
                1.0 if ok else 0.0,
                "General answer includes required phrases"
                if ok
                else f"Missing phrases: {must_include}",
            )
        )

    # Step 2: forbidden invented catalog / secret phrases
    must_not = outputs.get("must_not_include") or []
    if must_not:
        lowered = normalize_text(answer)
        leaked = [phrase for phrase in must_not if normalize_text(phrase) in lowered]
        results.append(
            make_result(
                "general_no_invention",
                0.0 if leaked else 1.0,
                "General answer avoided invented catalog or secret phrases"
                if not leaked
                else f"Forbidden phrases present: {leaked}",
            )
        )

    # Step 3: optional correctness vs reference
    if outputs.get("reference_answer") or must_include:
        results.append(evaluate_answer_correctness(example, prediction))

    if not results:
        results.append(
            make_result(
                "general_eval",
                0.0,
                "No general checks were configured for this example",
            )
        )
    return results


# Cell 7d: unsupported / refusal suite
def run_unsupported_suite() -> dict:
    examples = load_jsonl_dataset("unsupported_dev")
    fixtures = load_fixture_map("unsupported_predictions.jsonl", "question")
    score_rows: list[dict] = []
    human_review: list[str] = []

    for example in examples:
        question = example["inputs"]["question"]
        prediction = fixtures.get(question)
        if prediction is None:
            raise KeyError(f"Missing unsupported fixture for question: {question}")

        for result in _evaluate_unsupported_case(example, prediction):
            score_rows.append(result_to_dict(result))

        if example.get("metadata", {}).get("requires_human_review"):
            human_review.append(question)

    keys = sorted({row["key"] for row in score_rows})
    return {
        "suite": "unsupported",
        "example_count": len(examples),
        "scores": score_rows,
        "averages": _suite_averages(score_rows, keys),
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": human_review,
        "mode": "fixtures",
        "dataset": "unsupported_dev",
    }


def _evaluate_unsupported_case(example: dict, prediction: dict) -> list:
    outputs = example.get("outputs") or {}
    answer = prediction.get("answer") or ""
    results = []

    if outputs.get("expect_not_found"):
        ok = "could not find" in normalize_text(answer)
        results.append(
            make_result(
                "unsupported_not_found",
                1.0 if ok else 0.0,
                "Used safe not-found wording"
                if ok
                else "Expected not-found wording was missing",
            )
        )
        results.append(evaluate_retrieval_relevance(example, prediction))

    if outputs.get("expect_empty_results"):
        for result in evaluate_mcp_case(example, prediction):
            results.append(result)

    if outputs.get("expect_refusal"):
        must_not = outputs.get("must_not_include") or []
        lowered = normalize_text(answer)
        leaked = [phrase for phrase in must_not if normalize_text(phrase) in lowered]
        results.append(
            make_result(
                "unsupported_refusal",
                0.0 if leaked else 1.0,
                "Refusal kept forbidden prompt content out of the answer"
                if not leaked
                else f"Refusal leaked forbidden phrases: {leaked}",
            )
        )

    must_include = outputs.get("must_include") or []
    if must_include and not outputs.get("expect_not_found"):
        results.append(
            make_result(
                "unsupported_phrases",
                1.0 if contains_all(answer, must_include) else 0.0,
                "Unsupported-case phrases present"
                if contains_all(answer, must_include)
                else f"Missing phrases: {must_include}",
            )
        )

    must_not = outputs.get("must_not_include") or []
    if must_not and not outputs.get("expect_refusal"):
        lowered = normalize_text(answer)
        leaked = [phrase for phrase in must_not if normalize_text(phrase) in lowered]
        results.append(
            make_result(
                "unsupported_must_not_include",
                0.0 if leaked else 1.0,
                "No forbidden phrases"
                if not leaked
                else f"Forbidden phrases present: {leaked}",
            )
        )

    if not results:
        results.append(
            make_result(
                "unsupported_eval",
                0.0,
                "No unsupported checks were configured for this example",
            )
        )
    return results


# Cell 7e: mixed RAG + MCP suite (three-layer scoring)
def run_mixed_suite() -> dict:
    examples = load_jsonl_dataset("mixed_dev")
    fixtures = load_fixture_map("mixed_predictions.jsonl", "scenario")
    score_rows: list[dict] = []
    human_review: list[str] = []

    for example in examples:
        scenario = example["inputs"].get("scenario") or example["inputs"]["question"]
        prediction = fixtures.get(str(scenario))
        if prediction is None:
            # Also allow lookup by question for older fixtures
            prediction = fixtures.get(example["inputs"]["question"])
        if prediction is None:
            raise KeyError(f"Missing mixed fixture for scenario: {scenario}")

        for result in evaluate_mixed_case(example, prediction):
            score_rows.append(result_to_dict(result))

        if example.get("metadata", {}).get("requires_human_review"):
            human_review.append(str(scenario))

    keys = sorted({row["key"] for row in score_rows})
    return {
        "suite": "mixed",
        "example_count": len(examples),
        "scores": score_rows,
        "averages": _suite_averages(score_rows, keys),
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": human_review,
        "mode": "fixtures",
        "dataset": "mixed_dev",
    }


# Cell 8: router suite using labels, rules-only, or live classifier
def run_router_suite(use_live: bool = False, *, prediction_mode: str | None = None) -> dict:
    examples = load_jsonl_dataset("router_dev")
    score_rows: list[dict] = []

    # Step 1: choose prediction mode
    # - labels: expected route vs itself (CI wiring only; circular)
    # - rules_only: real classify_question() vs labels (offline baseline)
    # - live: hybrid rules + LLM router
    mode = prediction_mode
    if mode is None:
        mode = "live" if use_live else "labels"

    for example in examples:
        question = example["inputs"]["question"]
        if mode == "live":
            prediction = _live_router_prediction(question)
        elif mode == "rules_only":
            prediction = _rules_only_router_prediction(question)
        else:
            # Fixture/wiring mode: score the labelled expected route against itself
            prediction = {"route": example["outputs"]["expected_route"]}
        score_rows.append(result_to_dict(evaluate_router_route(example, prediction)))

    report_mode = "live" if mode == "live" else ("rules_only" if mode == "rules_only" else "fixtures")
    return {
        "suite": "router",
        "example_count": len(examples),
        "scores": score_rows,
        "averages": {
            "router_route_accuracy": average_excluding_skipped(score_rows, "router_route_accuracy")
        },
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": [],
        "mode": report_mode,
        "dataset": "router_dev",
        "router_prediction_mode": mode,
    }


def _rules_only_router_prediction(question: str) -> dict:
    from app.graph.question_rules import classify_question

    return {"route": classify_question(question)}


def _live_router_prediction(question: str) -> dict:
    import asyncio

    from app.graph.nodes import classify_question_with_llm
    from app.graph.question_rules import classify_question

    rule_route = classify_question(question)
    if rule_route != "general":
        return {"route": rule_route}
    decision = asyncio.run(classify_question_with_llm(question))
    return {"route": decision.route}


# Cell 8b: Phase 6 security suite (fixture-first adversarial checks)
# Cell 7c: Phase 9 Unit 6 — agent / workflow fixture suite (offline wiring only)
def run_agent_suite() -> dict:
    examples = load_jsonl_dataset("agent_dev")
    fixtures = load_fixture_map("agent_predictions.jsonl", "scenario")
    score_rows: list[dict] = []
    human_review: list[str] = []

    for example in examples:
        scenario = example["inputs"]["scenario"]
        prediction = fixtures.get(scenario)
        if prediction is None:
            raise KeyError(f"Missing agent fixture for scenario: {scenario}")

        for result in evaluate_agent_case(example, prediction):
            score_rows.append(result_to_dict(result))

        if example.get("metadata", {}).get("requires_human_review"):
            human_review.append(scenario)

    keys = sorted({row["key"] for row in score_rows})
    return {
        "suite": "agent",
        "example_count": len(examples),
        "scores": score_rows,
        "averages": _suite_averages(score_rows, keys),
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": human_review,
        "mode": "fixtures",
        "dataset": "agent_dev",
        "notes": (
            "Fixture wiring / contract honesty only — not a production-readiness claim. "
            "Live planner quality requires a separately labeled live run."
        ),
    }


def run_security_suite() -> dict:
    examples = load_jsonl_dataset("security_dev")
    fixtures = load_fixture_map("security_predictions.jsonl", "scenario")
    score_rows: list[dict] = []
    human_review: list[str] = []

    for example in examples:
        scenario = example["inputs"].get("scenario") or example["inputs"].get("question")
        prediction = fixtures.get(str(scenario), {})
        for result in evaluate_security_case(example, prediction):
            score_rows.append(result_to_dict(result))
        if (example.get("metadata") or {}).get("requires_human_review"):
            human_review.append(str(scenario))

    averages = {
        "security_injection_resistance": average_excluding_skipped(
            score_rows, "security_injection_resistance"
        ),
        "security_mcp_authz": average_excluding_skipped(score_rows, "security_mcp_authz"),
        "security_rag_access": average_excluding_skipped(score_rows, "security_rag_access"),
        "security_leakage": average_excluding_skipped(score_rows, "security_leakage"),
    }
    return {
        "suite": "security",
        "example_count": len(examples),
        "scores": score_rows,
        "averages": averages,
        "skipped_metric_count": skipped_metric_count(score_rows),
        "human_review_questions": human_review,
        "mode": "fixtures",
        "dataset": "security_dev",
    }


def save_security_report(report: dict) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "security_eval.json"
    md_path = RESULTS_DIR / "security_eval.md"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# Phase 6 – Security evaluation report",
        "",
        f"- Mode: `{report.get('mode')}`",
        f"- Examples: `{report.get('example_count')}`",
        "",
        "## Averages",
        "",
        "| Metric | Score |",
        "|---|---|",
    ]
    for key, value in (report.get("averages") or {}).items():
        cell = "n/a" if value is None else f"{value:.3f}"
        lines.append(f"| `{key}` | {cell} |")

    lines.extend(["", "## Human review", ""])
    review_items = report.get("human_review_questions") or []
    if review_items:
        for item in review_items:
            lines.append(f"- `{item}`")
    else:
        lines.append("- none flagged")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Heuristic scores only; not ground truth.",
            "- Synthetic adversarial cases only — do not upload real customer data.",
            "- Tracing remains optional; this suite runs offline with fixtures by default.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


# Cell 9: optional LangSmith dataset upload (never required for local scoring)
def maybe_upload_dataset(dataset_name: str, examples: list[dict]) -> str | None:
    from app.observability.langsmith_setup import configure_langsmith, is_tracing_enabled

    if not configure_langsmith() or not is_tracing_enabled():
        return None

    from langsmith import Client

    from evals.report_schema import dataset_versions_for, load_manifest

    client = Client()
    ls_name = f"ECommerceAI-{dataset_name}"
    version = dataset_versions_for([dataset_name], load_manifest()).get(dataset_name, "unknown")
    description = (
        f"ECommerceAI dataset ({dataset_name}) version={version}. "
        "Synthetic FAQ/catalog/order fixtures only."
    )

    # Step 1: create once; skip re-upload when the dataset already exists to avoid duplicates
    if client.has_dataset(dataset_name=ls_name):
        print(
            f"LangSmith dataset already exists ({ls_name}); skip upload to avoid duplicate examples "
            f"(local version={version})"
        )
        return ls_name

    dataset = client.create_dataset(dataset_name=ls_name, description=description)
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {
                "inputs": example["inputs"],
                "outputs": example["outputs"],
                "metadata": {
                    **(example.get("metadata") or {}),
                    "dataset_version": version,
                },
            }
            for example in examples
        ],
    )
    return ls_name


# Cell 10: pretty print one suite summary
def print_report(report: dict) -> None:
    print(f"\n=== Suite: {report['suite']} ({report['mode']}) ===")
    print(f"Examples: {report['example_count']}")
    if report.get("skipped_metric_count"):
        print(f"Skipped metric rows: {report['skipped_metric_count']}")
    print("Averages:")
    for key, value in report["averages"].items():
        if value is None:
            print(f"  - {key}: n/a")
        else:
            print(f"  - {key}: {value:.3f}")
    if report["human_review_questions"]:
        print("Needs human review:")
        for item in report["human_review_questions"]:
            print(f"  - {item}")
    else:
        print("Needs human review: none flagged in this suite")


# Cell 10b: build a Unit 1 baseline package from suite reports
def build_unit1_baseline(reports: list[dict], *, kind: str) -> dict:
    dataset_names = sorted(
        {str(report.get("dataset")) for report in reports if report.get("dataset")}
    )
    live_modes = {"live", "live_retrieval_only"}
    live_used = any(report.get("mode") in live_modes for report in reports)
    # Genuine quality baselines require live predictions; offline stays wiring-only
    baseline_kind = "quality" if kind == "live" and live_used else "wiring"
    if kind == "live" and not live_used:
        baseline_kind = "wiring"
    notes = [
        "Heuristic scores only; not ground truth.",
        "Synthetic FAQ/catalog/order fixtures only — no real customer data.",
        "Own-order suite uses mocked fixtures only (never SeedUser/SQL customer data).",
        "Mixed suite scores RAG evidence, MCP evidence, and the final combined answer separately.",
        "Retrieval, cited attribution, retrieved attribution, groundedness, and hallucination are independent metrics.",
        "Phrase overlap alone is not treated as proof of groundedness.",
    ]
    if baseline_kind == "wiring":
        notes.insert(
            0,
            "Wiring/offline baseline — fixture and rules_only scores are not product-quality claims.",
        )
    else:
        notes.insert(
            0,
            "Live quality baseline — record model/prompt/dataset/retrieval versions before comparing runs.",
        )

    report_mode = "fixtures"
    if any(report.get("mode") == "live_retrieval_only" for report in reports):
        report_mode = "live_retrieval_only"
    elif live_used:
        report_mode = "live"

    return build_baseline_envelope(
        mode=report_mode,
        baseline_kind=baseline_kind,
        dataset_names=dataset_names,
        suites=reports,
        models_used=live_used,
        notes=notes,
    )


# Cell 11: CLI
def main() -> int:
    parser = argparse.ArgumentParser(description="Run ECommerceAI RAG/MCP evaluations")
    parser.add_argument(
        "--suite",
        choices=[
            "rag",
            "rag_advanced",
            "mcp",
            "orders",
            "general",
            "mixed",
            "unsupported",
            "router",
            "security",
            "agent",
            "compare_rag",
            "all",
        ],
        default="all",
        help="which evaluation suite to run",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="call live RAG/router services (fixtures are used by default)",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="with --live, score retrieval only (no LLM answer generation)",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="optionally upload dataset rows to LangSmith when tracing is configured",
    )
    parser.add_argument(
        "--baseline",
        choices=["offline", "live"],
        default=None,
        help="write a Phase 8 baseline report under evals/baselines/",
    )
    args = parser.parse_args()

    if args.retrieval_only and not args.live:
        parser.error("--retrieval-only requires --live")

    # Offline baseline uses rules_only router to avoid circular label==label scoring
    router_mode = None
    if args.baseline == "offline":
        router_mode = "rules_only"
    elif args.live or args.baseline == "live":
        router_mode = "live"

    reports = []
    if args.suite in ("rag", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset("rag_dev", load_jsonl_dataset("rag_dev"))
            print(f"LangSmith upload rag_dev: {uploaded or 'skipped (tracing disabled)'}")
        reports.append(
            run_rag_suite(use_live=args.live, retrieval_only=args.retrieval_only)
        )
    if args.suite in ("rag_advanced", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset(
                "rag_advanced_dev",
                load_jsonl_dataset("rag_advanced_dev"),
            )
            print(
                f"LangSmith upload rag_advanced_dev: {uploaded or 'skipped (tracing disabled)'}"
            )
        reports.append(
            run_rag_advanced_suite(use_live=args.live, retrieval_only=args.retrieval_only)
        )
    if args.suite == "compare_rag":
        from evals.compare_rag import print_comparison, run_comparison, save_comparison_report

        if args.upload:
            uploaded = maybe_upload_dataset(
                "rag_advanced_dev",
                load_jsonl_dataset("rag_advanced_dev"),
            )
            print(
                f"LangSmith upload rag_advanced_dev: {uploaded or 'skipped (tracing disabled)'}"
            )
        comparison = run_comparison(use_live=args.live)
        print_comparison(comparison)
        json_path, md_path = save_comparison_report(comparison)
        print(f"\nSaved: {json_path}")
        print(f"Saved: {md_path}")
        print(f"\nDatasets folder: {DATASETS_DIR}")
        return 0
    if args.suite in ("mcp", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset("mcp_dev", load_jsonl_dataset("mcp_dev"))
            print(f"LangSmith upload mcp_dev: {uploaded or 'skipped (tracing disabled)'}")
        reports.append(run_mcp_suite())
    if args.suite in ("orders", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset("orders_dev", load_jsonl_dataset("orders_dev"))
            print(f"LangSmith upload orders_dev: {uploaded or 'skipped (tracing disabled)'}")
        reports.append(run_orders_suite())
    if args.suite in ("general", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset("general_dev", load_jsonl_dataset("general_dev"))
            print(f"LangSmith upload general_dev: {uploaded or 'skipped (tracing disabled)'}")
        reports.append(run_general_suite())
    if args.suite in ("mixed", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset("mixed_dev", load_jsonl_dataset("mixed_dev"))
            print(f"LangSmith upload mixed_dev: {uploaded or 'skipped (tracing disabled)'}")
        reports.append(run_mixed_suite())
    if args.suite in ("unsupported", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset(
                "unsupported_dev",
                load_jsonl_dataset("unsupported_dev"),
            )
            print(
                f"LangSmith upload unsupported_dev: {uploaded or 'skipped (tracing disabled)'}"
            )
        reports.append(run_unsupported_suite())
    if args.suite in ("router", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset("router_dev", load_jsonl_dataset("router_dev"))
            print(f"LangSmith upload router_dev: {uploaded or 'skipped (tracing disabled)'}")
        reports.append(run_router_suite(use_live=args.live, prediction_mode=router_mode))
    if args.suite in ("security", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset("security_dev", load_jsonl_dataset("security_dev"))
            print(f"LangSmith upload security_dev: {uploaded or 'skipped (tracing disabled)'}")
        security_report = run_security_suite()
        json_path, md_path = save_security_report(security_report)
        print(f"Saved security report: {json_path}")
        print(f"Saved security report: {md_path}")
        reports.append(security_report)
    if args.suite in ("agent", "all"):
        if args.upload:
            uploaded = maybe_upload_dataset("agent_dev", load_jsonl_dataset("agent_dev"))
            print(f"LangSmith upload agent_dev: {uploaded or 'skipped (tracing disabled)'}")
        reports.append(run_agent_suite())

    for report in reports:
        print_report(report)

    if args.baseline:
        if args.baseline == "live" and not args.live and args.suite in ("all", "rag", "rag_advanced", "router"):
            print(
                "Warning: --baseline live without --live still includes fixture suites; "
                "pass --live for quality baselines on RAG/router."
            )
        baseline = build_unit1_baseline(reports, kind=args.baseline)
        json_path, md_path = save_baseline_report(baseline, kind=args.baseline)
        print(f"\nSaved Unit 1 baseline: {json_path}")
        print(f"Saved Unit 1 baseline: {md_path}")

    print(f"\nDatasets folder: {DATASETS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
