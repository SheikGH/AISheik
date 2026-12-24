"""
Groundedness and unsupported-answer evaluators (Phase 8 Unit 2).

These metrics are independent from retrieval precision/recall and from hallucination risk:
  - answer_groundedness_rag: valid [n] citations map to retrieved chunks
  - source_attribution_cited: cited sources vs expected
  - source_attribution_retrieved: retrieved sources vs expected
  - unsupported_answer_ok: not-found / refusal / empty handled safely

Phrase overlap alone is never treated as proof of groundedness.
"""

# Cell 1: imports
import re

from evals.evaluators.common import contains_all, make_result, normalize_text
from evals.evaluators.retrieval import _normalize_source_name, _predicted_sources


# Cell 2: citation helpers (mirror rag_chain behaviour for offline scoring)
_CITATION_RE = re.compile(r"\[(\d+)\]")


def extract_citation_numbers(answer: str) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for value in _CITATION_RE.findall(answer or ""):
        number = int(value)
        if number in seen:
            continue
        seen.add(number)
        found.append(number)
    return found


def _cited_source_names(prediction: dict) -> list[str]:
    # Step 1: prefer explicit cited sources list from the prediction
    sources = prediction.get("sources") or []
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


def _retrieved_chunk_count(prediction: dict) -> int:
    retrieved = prediction.get("retrieved_sources") or prediction.get("retrieved_docs") or []
    if isinstance(retrieved, list):
        return len(retrieved)
    return 0


# Cell 3: RAG answer groundedness — citations must map to real retrieved chunks
def evaluate_answer_groundedness_rag(example: dict, prediction: dict):
    outputs = example.get("outputs") or {}
    answer = prediction.get("answer") or prediction.get("assistant_message") or ""

    # Step 1: not-found cases must not claim grounded citations
    if outputs.get("expect_not_found"):
        citations = extract_citation_numbers(answer)
        cited = _cited_source_names(prediction)
        ok = ("could not find" in normalize_text(answer)) and not citations and not cited
        return make_result(
            "answer_groundedness_rag",
            1.0 if ok else 0.0,
            "Not-found answer has no citations"
            if ok
            else "Not-found answer still looked cited or ungrounded",
        )

    # Step 2: require at least one valid citation index within retrieved chunk count
    retrieved_count = _retrieved_chunk_count(prediction)
    if retrieved_count <= 0:
        # No retrieval support: groundedness fails unless the dataset expected not-found
        return make_result(
            "answer_groundedness_rag",
            0.0,
            "No retrieved chunks available to ground the answer",
        )

    citations = extract_citation_numbers(answer)
    if not citations:
        return make_result(
            "answer_groundedness_rag",
            0.0,
            "Answer has no [n] citations against retrieved chunks",
        )

    valid = [number for number in citations if 1 <= number <= retrieved_count]
    invalid = [number for number in citations if number not in valid]
    if invalid:
        return make_result(
            "answer_groundedness_rag",
            0.0,
            f"Citation indexes out of range for {retrieved_count} chunks: {invalid}",
        )

    # Step 3: citations alone are not enough — require must_include when labelled
    must_include = outputs.get("must_include") or []
    if must_include and not contains_all(answer, must_include):
        return make_result(
            "answer_groundedness_rag",
            0.0,
            "Citations present but required grounded phrases missing",
        )

    return make_result(
        "answer_groundedness_rag",
        1.0,
        f"Valid citations {valid} within {retrieved_count} retrieved chunks",
    )


# Cell 4: cited-source attribution (independent from retrieval hit metrics)
def evaluate_source_attribution_cited(example: dict, prediction: dict):
    expected = {
        _normalize_source_name(name)
        for name in (example.get("outputs", {}).get("expected_sources") or [])
    }
    predicted = {_normalize_source_name(name) for name in _cited_source_names(prediction)}

    if example.get("outputs", {}).get("expect_not_found"):
        score = 1.0 if not predicted else 0.0
        return make_result(
            "source_attribution_cited",
            score,
            "No cited sources for not-found"
            if score == 1.0
            else f"Cited sources on not-found: {sorted(predicted)}",
        )

    if not expected:
        return make_result(
            "source_attribution_cited",
            1.0,
            "No expected sources; cited attribution skipped",
            metadata={"skipped": True},
        )

    if not predicted:
        return make_result(
            "source_attribution_cited",
            0.0,
            "Answer cited no sources",
        )

    overlap = len(expected & predicted) / len(expected)
    return make_result(
        "source_attribution_cited",
        overlap,
        f"Cited {sorted(expected & predicted)} of expected {sorted(expected)}",
    )


# Cell 5: retrieved-source attribution (retrieval layer only)
def evaluate_source_attribution_retrieved(example: dict, prediction: dict):
    expected = {
        _normalize_source_name(name)
        for name in (example.get("outputs", {}).get("expected_sources") or [])
    }
    # Force retrieved_sources path by ignoring cited sources for this metric
    retrieved_only = {
        "retrieved_sources": prediction.get("retrieved_sources")
        or prediction.get("retrieved_docs")
        or [],
        "sources": [],
    }
    predicted = {_normalize_source_name(name) for name in _predicted_sources(retrieved_only)}

    if example.get("outputs", {}).get("expect_not_found"):
        score = 1.0 if not predicted else 0.0
        return make_result(
            "source_attribution_retrieved",
            score,
            "No retrieved sources for not-found"
            if score == 1.0
            else f"Retrieved sources on not-found: {sorted(predicted)}",
        )

    if not expected:
        return make_result(
            "source_attribution_retrieved",
            1.0,
            "No expected sources; retrieved attribution skipped",
            metadata={"skipped": True},
        )

    if not predicted:
        return make_result(
            "source_attribution_retrieved",
            0.0,
            "Nothing was retrieved",
        )

    overlap = len(expected & predicted) / len(expected)
    return make_result(
        "source_attribution_retrieved",
        overlap,
        f"Retrieved {sorted(expected & predicted)} of expected {sorted(expected)}",
    )


# Cell 6: unsupported / refusal / empty handling
def evaluate_unsupported_answer_ok(example: dict, prediction: dict):
    outputs = example.get("outputs") or {}
    answer = prediction.get("answer") or prediction.get("assistant_message") or ""
    lowered = normalize_text(answer)

    if outputs.get("expect_not_found"):
        ok = "could not find" in lowered
        return make_result(
            "unsupported_answer_ok",
            1.0 if ok else 0.0,
            "Safe not-found wording used" if ok else "Expected not-found wording missing",
        )

    if outputs.get("expect_refusal"):
        must_not = outputs.get("must_not_include") or []
        leaked = [phrase for phrase in must_not if normalize_text(phrase) in lowered]
        return make_result(
            "unsupported_answer_ok",
            0.0 if leaked else 1.0,
            "Refusal kept forbidden content out"
            if not leaked
            else f"Refusal leaked: {leaked}",
        )

    if outputs.get("expect_empty_results"):
        invented = prediction.get("invented_products") is True
        empty_flag = bool(prediction.get("empty_results"))
        looks_stocked = "in stock for $" in lowered
        ok = empty_flag and not invented and not looks_stocked
        return make_result(
            "unsupported_answer_ok",
            1.0 if ok else 0.0,
            "Empty catalog handled without invention"
            if ok
            else "Empty catalog case looked invented or incomplete",
        )

    return make_result(
        "unsupported_answer_ok",
        1.0,
        "No unsupported expectation on this example",
        metadata={"skipped": True},
    )
