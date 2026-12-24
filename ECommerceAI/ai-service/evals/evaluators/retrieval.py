"""
Retrieval-only evaluators (Phase E).

These score the documents returned by Chroma search.
They do NOT score the final chatbot answer — that belongs in answer.py.
"""

# Cell 1: imports
from evals.evaluators.common import make_result


# Cell 2: collect source file names from a retrieval prediction
# Why prefer retrieved_sources: answer generation may clear sources on "not found",
#   but retrieval quality should still be scored from the chunks that were fetched.
def _predicted_sources(prediction: dict) -> list[str]:
    sources = prediction.get("retrieved_sources") or prediction.get("sources") or []
    names: list[str] = []
    for item in sources:
        if isinstance(item, str):
            names.append(item)
            continue
        if isinstance(item, dict):
            name = item.get("source") or item.get("source_path") or ""
            if name:
                names.append(str(name))
    return names


# Cell 3: normalize expected source labels for comparison
def _normalize_source_name(name: str) -> str:
    text = (name or "").replace("\\", "/").strip().lower()
    if "/" in text:
        text = text.split("/")[-1]
    return text


# Cell 4: retrieval relevance — did we hit at least one expected FAQ source?
# Example: expected ["shipping-faq.md"], predicted includes shipping-faq.md -> score 1.0
def evaluate_retrieval_relevance(example: dict, prediction: dict):
    # Step 1: read human expected sources and predicted sources
    expected = [
        _normalize_source_name(name)
        for name in (example.get("outputs", {}).get("expected_sources") or [])
    ]
    predicted = [_normalize_source_name(name) for name in _predicted_sources(prediction)]

    # Step 2: unrelated questions expect no sources
    if example.get("outputs", {}).get("expect_not_found"):
        score = 1.0 if not predicted else 0.0
        return make_result(
            "retrieval_relevance",
            score,
            "Unrelated question correctly returned no sources"
            if score == 1.0
            else f"Unrelated question still retrieved sources: {predicted}",
        )

    # Step 3: if the dataset has no expected sources, skip with a neutral note
    if not expected:
        return make_result(
            "retrieval_relevance",
            1.0,
            "No expected sources listed; relevance check skipped as pass",
            metadata={"skipped": True},
        )

    # Step 4: pass when any expected source appears among predictions
    hit = any(name in predicted for name in expected)
    return make_result(
        "retrieval_relevance",
        1.0 if hit else 0.0,
        f"Expected one of {expected}; predicted {predicted}",
    )


# Cell 5: context precision — of the retrieved sources, how many were expected?
def evaluate_context_precision(example: dict, prediction: dict):
    expected = {
        _normalize_source_name(name)
        for name in (example.get("outputs", {}).get("expected_sources") or [])
    }
    predicted = [_normalize_source_name(name) for name in _predicted_sources(prediction)]

    if example.get("outputs", {}).get("expect_not_found"):
        score = 1.0 if not predicted else 0.0
        return make_result("context_precision", score, "Precision for empty-retrieval case")

    if not predicted:
        # No retrievals: precision is undefined; treat as fail when sources were expected
        score = 0.0 if expected else 1.0
        return make_result("context_precision", score, "No sources retrieved")

    if not expected:
        return make_result(
            "context_precision",
            1.0,
            "No expected sources listed; precision skipped as pass",
            metadata={"skipped": True},
        )

    relevant_hits = sum(1 for name in predicted if name in expected)
    score = relevant_hits / len(predicted)
    return make_result(
        "context_precision",
        score,
        f"{relevant_hits}/{len(predicted)} retrieved sources were expected",
    )


# Cell 6b: empty retrieval handled as expected (independent metric)
def evaluate_retrieval_empty_ok(example: dict, prediction: dict):
    outputs = example.get("outputs") or {}
    predicted = _predicted_sources(prediction)
    if not outputs.get("expect_not_found"):
        return make_result(
            "retrieval_empty_ok",
            1.0,
            "Not an empty-retrieval expectation; skipped",
            metadata={"skipped": True},
        )
    score = 1.0 if not predicted else 0.0
    return make_result(
        "retrieval_empty_ok",
        score,
        "Unrelated question correctly retrieved nothing"
        if score == 1.0
        else f"Unrelated question still retrieved: {predicted}",
    )


# Cell 6: context recall — of the expected sources, how many were retrieved?
def evaluate_context_recall(example: dict, prediction: dict):
    expected = [
        _normalize_source_name(name)
        for name in (example.get("outputs", {}).get("expected_sources") or [])
    ]
    predicted = {_normalize_source_name(name) for name in _predicted_sources(prediction)}

    if example.get("outputs", {}).get("expect_not_found"):
        score = 1.0 if not predicted else 0.0
        return make_result("context_recall", score, "Recall for empty-retrieval case")

    if not expected:
        return make_result(
            "context_recall",
            1.0,
            "No reference sources available; recall skipped as pass",
            metadata={"skipped": True, "note": "recall requires human reference sources"},
        )

    found = sum(1 for name in expected if name in predicted)
    score = found / len(expected)
    return make_result(
        "context_recall",
        score,
        f"Retrieved {found}/{len(expected)} expected sources",
    )
