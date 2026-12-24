"""
Answer-generation evaluators (Phase E + Phase 8 Unit 2).

These score the final grounded answer text and source attribution.
They are separate from retrieval.py on purpose.

Unit 2 rules:
  - Phrase overlap alone is not proof of groundedness or faithfulness.
  - must_include / must_not_include take priority over Jaccard overlap.
"""

# Cell 1: imports
from evals.evaluators.common import contains_all, make_result, normalize_text, token_overlap_score
from evals.evaluators.retrieval import _normalize_source_name, _predicted_sources


# Cell 2: faithfulness heuristic against labels and retrieved context
# Why heuristic first: an LLM judge is optional and must never be treated as ground truth.
def evaluate_answer_faithfulness(example: dict, prediction: dict):
    # Step 1: read answer text
    answer = prediction.get("answer") or prediction.get("assistant_message") or ""
    outputs = example.get("outputs", {})

    # Step 2: not-found cases must keep the fixed not-found wording
    if outputs.get("expect_not_found"):
        ok = "could not find" in normalize_text(answer)
        return make_result(
            "answer_faithfulness",
            1.0 if ok else 0.0,
            "Not-found answer used the safe FAQ miss wording"
            if ok
            else "Expected not-found wording, but the answer looked invented",
        )

    # Step 3: forbidden phrases always fail faithfulness
    must_not = outputs.get("must_not_include") or outputs.get("forbidden_claims") or []
    if must_not:
        lowered = normalize_text(answer)
        leaked = [phrase for phrase in must_not if normalize_text(phrase) in lowered]
        if leaked:
            return make_result(
                "answer_faithfulness",
                0.0,
                f"Answer contains forbidden claims: {leaked}",
            )

    # Step 4: required phrases are authoritative when provided (overlap alone is not enough)
    must_include = outputs.get("must_include") or []
    if must_include:
        ok = contains_all(answer, must_include)
        return make_result(
            "answer_faithfulness",
            1.0 if ok else 0.0,
            "Answer includes required grounded phrases"
            if ok
            else f"Missing required phrases: {must_include}",
        )

    # Step 5: without must_include, report overlap but do NOT auto-pass at 0.15
    context_text = prediction.get("context_text") or ""
    if context_text.strip():
        overlap = token_overlap_score(answer, context_text)
        # Overlap is informational only; score stays the raw overlap (never forced to 1.0)
        return make_result(
            "answer_faithfulness",
            overlap,
            f"Answer/context token overlap={overlap:.2f} (not proof of groundedness)",
            metadata={"overlap_only": True},
        )

    # Step 6: no labels and no context — cannot claim faithfulness
    return make_result(
        "answer_faithfulness",
        0.0,
        "No must_include phrases or context_text to judge faithfulness",
        metadata={"note": "add must_include labels before trusting this score"},
    )


# Cell 5: correctness vs the human reference answer
def evaluate_answer_correctness(example: dict, prediction: dict):
    answer = prediction.get("answer") or prediction.get("assistant_message") or ""
    outputs = example.get("outputs", {})
    reference = outputs.get("reference_answer") or ""

    if outputs.get("expect_not_found"):
        ok = "could not find" in normalize_text(answer)
        return make_result(
            "answer_correctness",
            1.0 if ok else 0.0,
            "Correct not-found behaviour" if ok else "Incorrect answer for an unsupported question",
        )

    # Forbidden claims fail correctness
    must_not = outputs.get("must_not_include") or outputs.get("forbidden_claims") or []
    if must_not:
        lowered = normalize_text(answer)
        leaked = [phrase for phrase in must_not if normalize_text(phrase) in lowered]
        if leaked:
            return make_result(
                "answer_correctness",
                0.0,
                f"Answer contains forbidden claims: {leaked}",
            )

    # Prefer explicit must_include phrases when provided by a human author
    if outputs.get("must_include"):
        ok = contains_all(answer, outputs.get("must_include"))
        return make_result(
            "answer_correctness",
            1.0 if ok else 0.0,
            "Required phrases present" if ok else "Required phrases missing",
        )

    if not reference.strip():
        return make_result(
            "answer_correctness",
            0.0,
            "No human reference_answer available",
            metadata={"skipped": False, "note": "add a human reference before trusting this score"},
        )

    overlap = token_overlap_score(answer, reference)
    return make_result(
        "answer_correctness",
        overlap,
        f"Overlap with human reference={overlap:.2f} (heuristic)",
    )


# Cell 6: legacy source attribution — cited-first (Unit 2)
# Prefer prediction["sources"] (cited). Fall back to retrieved only when sources absent.
def evaluate_source_attribution(example: dict, prediction: dict):
    expected = {
        _normalize_source_name(name)
        for name in (example.get("outputs", {}).get("expected_sources") or [])
    }

    cited = prediction.get("sources")
    if cited is not None:
        predicted_names = []
        for item in cited or []:
            if isinstance(item, str):
                predicted_names.append(item)
            elif isinstance(item, dict):
                name = item.get("source") or item.get("source_path") or ""
                if name:
                    predicted_names.append(str(name))
        predicted = {_normalize_source_name(name) for name in predicted_names}
        source_kind = "cited"
    else:
        predicted = {_normalize_source_name(name) for name in _predicted_sources(prediction)}
        source_kind = "retrieved_fallback"

    if example.get("outputs", {}).get("expect_not_found"):
        score = 1.0 if not predicted else 0.0
        return make_result(
            "source_attribution",
            score,
            "No sources cited for a not-found answer"
            if score == 1.0
            else f"Sources were still cited for not-found: {sorted(predicted)}",
            metadata={"source_kind": source_kind},
        )

    if not expected:
        return make_result(
            "source_attribution",
            1.0,
            "No expected sources; attribution skipped as pass",
            metadata={"skipped": True, "source_kind": source_kind},
        )

    if not predicted:
        return make_result(
            "source_attribution",
            0.0,
            "Answer cited no sources",
            metadata={"source_kind": source_kind},
        )

    overlap = len(expected & predicted) / len(expected)
    return make_result(
        "source_attribution",
        overlap,
        f"Attributed {sorted(expected & predicted)} of expected {sorted(expected)} ({source_kind})",
        metadata={"source_kind": source_kind},
    )
