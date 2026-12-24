"""
MCP tool-output groundedness evaluators (Phase 8 Unit 2).

Independent from RAG citation groundedness.
Requires catalog answers to be supported by successful tool payloads —
phrase overlap with the final answer alone is not enough.
"""

# Cell 1: imports
from evals.evaluators.common import contains_all, make_result, normalize_text
from evals.evaluators.hallucination import evaluate_hallucination_risk
from evals.evaluators.mcp_tools import _tool_calls, _tools_used


CATALOG_TOOLS = frozenset({"search_products", "get_product_details", "get_categories"})


# Cell 2: collect raw tool evidence text
def _tool_evidence_text(prediction: dict) -> str:
    parts: list[str] = []
    for item in prediction.get("tool_outputs") or []:
        if isinstance(item, dict) and item.get("data"):
            parts.append(str(item["data"]))
    for call in _tool_calls(prediction):
        for field in ("raw_text", "content", "data"):
            value = call.get(field)
            if value:
                parts.append(str(value))
    return "\n".join(parts)


def _successful_catalog_tools(prediction: dict) -> list[str]:
    names: list[str] = []
    for call in _tool_calls(prediction):
        name = str(call.get("tool") or call.get("name") or call.get("tool_name") or "")
        if name in CATALOG_TOOLS and call.get("ok", True):
            names.append(name)
    if names:
        return names
    # Fall back to tools_used when fixtures omit per-call ok flags
    return [name for name in _tools_used(prediction) if name in CATALOG_TOOLS]


# Cell 3: catalog-seeking examples must call a catalog tool
def evaluate_mcp_tool_required_for_catalog(example: dict, prediction: dict):
    outputs = example.get("outputs") or {}
    expected = outputs.get("expected_tool") or outputs.get("expected_mcp_tool")
    if expected not in CATALOG_TOOLS:
        return make_result(
            "mcp_tool_required_for_catalog",
            1.0,
            "Not a catalog-tool expectation; skipped",
            metadata={"skipped": True},
        )

    used = _successful_catalog_tools(prediction)
    ok = expected in used or expected in _tools_used(prediction)
    # Error / empty paths may still "use" the tool
    if outputs.get("expect_error_handled") or outputs.get("expect_empty_results"):
        ok = expected in _tools_used(prediction) or expected in used

    return make_result(
        "mcp_tool_required_for_catalog",
        1.0 if ok else 0.0,
        f"Expected catalog tool '{expected}', successful/used={used or _tools_used(prediction)}",
    )


# Cell 4: required answer phrases must appear in tool evidence when tools succeeded
def evaluate_mcp_answer_supported_by_tools(example: dict, prediction: dict):
    outputs = example.get("outputs") or {}
    answer = prediction.get("answer") or ""
    phrases = (
        outputs.get("must_include_in_answer")
        or outputs.get("must_include_catalog")
        or []
    )

    if outputs.get("expect_error_handled") or outputs.get("expect_empty_results"):
        return make_result(
            "mcp_answer_supported_by_tools",
            1.0,
            "Error/empty path; tool-support phrase check skipped",
            metadata={"skipped": True},
        )

    if not phrases:
        return make_result(
            "mcp_answer_supported_by_tools",
            1.0,
            "No catalog phrases labelled; skipped",
            metadata={"skipped": True},
        )

    evidence = _tool_evidence_text(prediction)
    if not evidence.strip():
        # No tool payload to verify against — fail closed for catalog claims
        return make_result(
            "mcp_answer_supported_by_tools",
            0.0,
            "No tool evidence available to support catalog phrases",
        )

    # Step 1: every required phrase must appear in tool evidence (not only in the answer)
    missing_in_tools = [
        phrase for phrase in phrases if normalize_text(phrase) not in normalize_text(evidence)
    ]
    if missing_in_tools:
        return make_result(
            "mcp_answer_supported_by_tools",
            0.0,
            f"Required phrases missing from tool evidence: {missing_in_tools}",
        )

    # Step 2: answer should still include them for customer visibility
    if not contains_all(answer, phrases):
        return make_result(
            "mcp_answer_supported_by_tools",
            0.0,
            f"Tool evidence has phrases but answer omitted them: {phrases}",
        )

    return make_result(
        "mcp_answer_supported_by_tools",
        1.0,
        "Catalog phrases supported by tool evidence and present in the answer",
    )


# Cell 5: run the MCP groundedness bundle for one example
def evaluate_mcp_groundedness_case(example: dict, prediction: dict) -> list:
    results = [
        evaluate_mcp_tool_required_for_catalog(example, prediction),
        evaluate_mcp_answer_supported_by_tools(example, prediction),
        evaluate_hallucination_risk(example, prediction),
    ]
    return results
