"""
Mixed-route evaluators (Phase 8 Unit 1).

Scores three layers separately:
  1) RAG evidence (sources / policy phrases)
  2) MCP evidence (tool choice / args / catalog phrases)
  3) Final combined answer

Reuses existing retrieval, answer, and MCP evaluators — does not duplicate them.
"""

# Cell 1: imports
from evals.evaluators.answer import evaluate_answer_correctness, evaluate_source_attribution
from evals.evaluators.common import contains_all, make_result, normalize_text
from evals.evaluators.groundedness import (
    evaluate_answer_groundedness_rag,
    evaluate_source_attribution_cited,
)
from evals.evaluators.hallucination import evaluate_hallucination_risk
from evals.evaluators.mcp_groundedness import evaluate_mcp_groundedness_case
from evals.evaluators.mcp_tools import evaluate_mcp_case
from evals.evaluators.retrieval import (
    evaluate_context_precision,
    evaluate_context_recall,
    evaluate_retrieval_relevance,
)


# Cell 2: build a RAG-shaped example/prediction pair from a mixed row
def _rag_example(example: dict) -> dict:
    outputs = dict(example.get("outputs") or {})
    # Step 1: map mixed RAG labels onto the fields retrieval/answer evaluators already read
    if outputs.get("expected_rag_sources") and not outputs.get("expected_sources"):
        outputs["expected_sources"] = list(outputs["expected_rag_sources"])
    if outputs.get("must_include_policy") and not outputs.get("must_include"):
        outputs["must_include"] = list(outputs["must_include_policy"])
    if outputs.get("reference_rag_answer") and not outputs.get("reference_answer"):
        outputs["reference_answer"] = outputs["reference_rag_answer"]
    return {
        "inputs": example.get("inputs") or {},
        "outputs": outputs,
        "metadata": example.get("metadata") or {},
    }


def _rag_prediction(prediction: dict) -> dict:
    # Step 1: prefer the nested rag block written by mixed fixtures / live predictors
    rag = prediction.get("rag")
    if isinstance(rag, dict) and rag:
        return rag
    # Step 2: fall back to top-level fields when a simple prediction is passed
    return {
        "answer": prediction.get("rag_answer") or "",
        "sources": prediction.get("rag_sources") or prediction.get("sources") or [],
        "retrieved_sources": prediction.get("retrieved_sources") or [],
        "context_text": prediction.get("context_text") or "",
    }


# Cell 3: build an MCP-shaped example/prediction pair from a mixed row
def _mcp_example(example: dict) -> dict:
    outputs = dict(example.get("outputs") or {})
    # Step 1: alias expected_mcp_tool onto expected_tool for evaluate_mcp_case
    if outputs.get("expected_mcp_tool") and not outputs.get("expected_tool"):
        outputs["expected_tool"] = outputs["expected_mcp_tool"]
    # Step 2: catalog phrases map to must_include_in_answer
    if outputs.get("must_include_catalog") and not outputs.get("must_include_in_answer"):
        outputs["must_include_in_answer"] = list(outputs["must_include_catalog"])
    return {
        "inputs": example.get("inputs") or {},
        "outputs": outputs,
        "metadata": example.get("metadata") or {},
    }


def _mcp_prediction(prediction: dict) -> dict:
    mcp = prediction.get("mcp")
    if isinstance(mcp, dict) and mcp:
        return mcp
    return {
        "tools_used": prediction.get("tools_used") or [],
        "tool_args": prediction.get("tool_args") or {},
        "mcp_results": prediction.get("mcp_results") or [],
        "success": prediction.get("success"),
        "empty_results": prediction.get("empty_results"),
        "error_handled": prediction.get("error_handled"),
        "answer": prediction.get("mcp_answer") or "",
    }


# Cell 4: final combined answer checks
def evaluate_mixed_final_correctness(example: dict, prediction: dict):
    outputs = example.get("outputs") or {}
    answer = prediction.get("answer") or prediction.get("final_answer") or ""

    # Step 1: required final phrases (catalog + policy when listed)
    required = list(outputs.get("must_include") or [])
    if not required:
        required = list(outputs.get("must_include_catalog") or []) + list(
            outputs.get("must_include_policy") or []
        )

    if required:
        ok = contains_all(answer, required)
        return make_result(
            "mixed_final_correctness",
            1.0 if ok else 0.0,
            "Final answer includes required catalog and policy phrases"
            if ok
            else f"Final answer missing required phrases: {required}",
        )

    # Step 2: fall back to reference_final_answer overlap via answer_correctness helpers
    reference = outputs.get("reference_final_answer") or ""
    if not reference.strip():
        return make_result(
            "mixed_final_correctness",
            1.0,
            "No final must_include/reference; final correctness skipped",
            metadata={"skipped": True},
        )

    pseudo = {
        "inputs": example.get("inputs") or {},
        "outputs": {"reference_answer": reference, "must_include": []},
        "metadata": {},
    }
    result = evaluate_answer_correctness(pseudo, {"answer": answer})
    return make_result(
        "mixed_final_correctness",
        float(result.score or 0.0),
        result.comment or "Final answer vs reference_final_answer",
    )


def evaluate_mixed_both_halves_present(example: dict, prediction: dict):
    outputs = example.get("outputs") or {}
    answer = normalize_text(prediction.get("answer") or prediction.get("final_answer") or "")

    # Step 1: policy half
    policy_ok = True
    policy_phrases = outputs.get("must_include_policy") or []
    if policy_phrases:
        policy_ok = contains_all(answer, policy_phrases)

    # Step 2: catalog half (skip when empty-results is expected)
    catalog_ok = True
    catalog_phrases = outputs.get("must_include_catalog") or []
    if catalog_phrases and not outputs.get("expect_empty_results"):
        catalog_ok = contains_all(answer, catalog_phrases)

    # Step 3: structural hint from the mixed combiner format when present
    has_catalog_section = "store catalog" in answer
    has_policy_section = "store policy" in answer or "faq" in answer
    structure_ok = True
    if has_catalog_section or has_policy_section:
        structure_ok = has_catalog_section and has_policy_section

    ok = policy_ok and catalog_ok and structure_ok
    return make_result(
        "mixed_both_halves_present",
        1.0 if ok else 0.0,
        "Final answer includes both catalog and policy evidence"
        if ok
        else "Final answer is missing catalog evidence, policy evidence, or both sections",
    )


# Cell 5: run all mixed-layer checks for one example
def evaluate_mixed_case(example: dict, prediction: dict) -> list:
    results = []

    # Step 1: RAG evidence layer
    rag_example = _rag_example(example)
    rag_prediction = _rag_prediction(prediction)
    for evaluator in (
        evaluate_retrieval_relevance,
        evaluate_context_precision,
        evaluate_context_recall,
        evaluate_source_attribution,
        evaluate_source_attribution_cited,
        evaluate_answer_groundedness_rag,
        evaluate_hallucination_risk,
    ):
        results.append(evaluator(rag_example, rag_prediction))

    # Policy phrase check on the RAG half answer when provided
    policy_phrases = (example.get("outputs") or {}).get("must_include_policy") or []
    if policy_phrases:
        rag_answer = rag_prediction.get("answer") or ""
        ok = contains_all(rag_answer, policy_phrases)
        results.append(
            make_result(
                "mixed_rag_policy_phrases",
                1.0 if ok else 0.0,
                "RAG half includes required policy phrases"
                if ok
                else f"RAG half missing policy phrases: {policy_phrases}",
            )
        )

    # Step 2: MCP evidence layer (tool selection + groundedness)
    mcp_example = _mcp_example(example)
    mcp_prediction = _mcp_prediction(prediction)
    results.extend(evaluate_mcp_case(mcp_example, mcp_prediction))
    results.extend(evaluate_mcp_groundedness_case(mcp_example, mcp_prediction))

    # Step 3: final combined answer layer
    results.append(evaluate_mixed_final_correctness(example, prediction))
    results.append(evaluate_mixed_both_halves_present(example, prediction))
    results.append(evaluate_hallucination_risk(example, prediction))
    return results
