"""
Shared helpers for evaluators (notebook style).

Important:
  - heuristic scores are repeatable checks against human references
  - llm_judge scores (if added later) must be labelled and never treated as ground truth
"""

# Cell 1: imports
from langsmith.evaluation import EvaluationResult


# Cell 2: normalize text for simple overlap checks
def normalize_text(text: str) -> str:
    return " ".join((text or "").lower().split())


# Cell 3: true when every required phrase appears in the answer text
def contains_all(text: str, phrases: list[str] | None) -> bool:
    # Step 1: no required phrases means the check is skipped as a pass
    if not phrases:
        return True

    # Step 2: compare on normalized text
    haystack = normalize_text(text)
    return all(normalize_text(phrase) in haystack for phrase in phrases)


# Cell 4: Jaccard-like overlap between two bags of words (0.0 to 1.0)
def token_overlap_score(left: str, right: str) -> float:
    left_tokens = set(normalize_text(left).split())
    right_tokens = set(normalize_text(right).split())
    if not left_tokens or not right_tokens:
        return 0.0
    shared = left_tokens & right_tokens
    return len(shared) / len(left_tokens | right_tokens)


# Cell 5: build one LangSmith-compatible EvaluationResult
# evaluator_type is stored in metadata so dashboards can separate heuristic vs llm_judge vs human
def make_result(
    key: str,
    score: float,
    comment: str,
    *,
    evaluator_type: str = "heuristic",
    metadata: dict | None = None,
) -> EvaluationResult:
    # Step 1: clamp the score into 0..1 for consistent averaging
    clamped = max(0.0, min(1.0, float(score)))

    # Step 2: attach evaluator_type so an LLM judge is never mistaken for ground truth
    info = {"evaluator_type": evaluator_type}
    if metadata:
        info.update(metadata)

    # Step 3: return the SDK result object
    return EvaluationResult(key=key, score=clamped, comment=comment, metadata=info)
