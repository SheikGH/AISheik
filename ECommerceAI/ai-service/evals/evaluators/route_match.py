"""
Route-match helper for chat/experiment suites (Phase F).
"""

from evals.evaluators.common import make_result


def evaluate_route_match(example: dict, prediction: dict):
    expected = (example.get("outputs", {}).get("expected_route") or "").strip()
    actual = (prediction.get("route") or "").strip()
    if not expected:
        return make_result(
            "route_match",
            1.0,
            "No expected_route; skipped as pass",
            metadata={"skipped": True},
        )
    ok = expected == actual
    return make_result(
        "route_match",
        1.0 if ok else 0.0,
        f"Expected route '{expected}', got '{actual}'",
    )
