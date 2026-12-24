"""
Context relevance evaluator (Advanced RAG Step 5).

Plain meaning:
  Did the retrieved context talk about the same topic as the question?

This is different from precision/recall against expected source filenames.
It checks whether the retrieved text itself looks on-topic.
"""

# Cell 1: imports
from evals.evaluators.common import make_result, normalize_text, token_overlap_score
from evals.evaluators.retrieval import _normalize_source_name, _predicted_sources


# Cell 2: build a single context string from the prediction
def _context_text(prediction: dict) -> str:
    # Step 1: prefer an explicit context_text field from the runner
    explicit = prediction.get("context_text") or ""
    if explicit.strip():
        return explicit

    # Step 2: fall back to retrieved/source excerpts
    pieces = []
    for item in prediction.get("retrieved_sources") or prediction.get("sources") or []:
        if isinstance(item, dict):
            pieces.append(item.get("content") or item.get("excerpt") or "")
        elif isinstance(item, str):
            pieces.append(item)
    return "\n".join(pieces)


# Cell 3: context relevance score
# Example: question about shipping + shipping FAQ context -> high score
def evaluate_context_relevance(example: dict, prediction: dict):
    # Step 1: read the question and any human labels
    question = example.get("inputs", {}).get("question") or ""
    outputs = example.get("outputs", {})
    context = _context_text(prediction)
    predicted = [_normalize_source_name(name) for name in _predicted_sources(prediction)]

    # Step 2: not-found cases should have empty / irrelevant context
    if outputs.get("expect_not_found"):
        score = 1.0 if not predicted and not context.strip() else 0.0
        return make_result(
            "context_relevance",
            score,
            "No context retrieved for an unsupported question"
            if score == 1.0
            else f"Unsupported question still had context/sources: {predicted}",
        )

    # Step 3: no context when we expected an answer is a fail
    if not context.strip():
        return make_result("context_relevance", 0.0, "No retrieved context text available")

    # Step 4: overlap between the question and the retrieved context
    overlap = token_overlap_score(question, context)

    # Step 5: small bonus when an expected source filename appears
    expected = {
        _normalize_source_name(name)
        for name in (outputs.get("expected_sources") or [])
    }
    source_bonus = 0.0
    if expected and any(name in expected for name in predicted):
        source_bonus = 0.25

    # Step 6: combine overlap with optional source bonus (capped at 1.0)
    #   Why normalize question text in the comment: short questions often share few tokens
    score = min(1.0, overlap + source_bonus)
    if score < 0.15 and expected:
        # Expected sources exist but overlap stayed tiny — still give partial credit for a source hit
        score = max(score, source_bonus)

    return make_result(
        "context_relevance",
        score,
        f"question/context overlap={overlap:.2f}, source_bonus={source_bonus:.2f}",
        metadata={"question_normalized": normalize_text(question)[:80]},
    )
