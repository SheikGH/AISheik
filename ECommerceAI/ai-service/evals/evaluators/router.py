"""
Router evaluators (Phase E helper).

Scores whether the hybrid/LLM router chose the human-labelled route.
"""

from evals.evaluators.common import make_result


def evaluate_router_route(example: dict, prediction: dict):
    expected = (example.get("outputs", {}).get("expected_route") or "").strip()
    actual = (prediction.get("route") or "").strip()
    ok = bool(expected) and expected == actual
    return make_result(
        "router_route_accuracy",
        1.0 if ok else 0.0,
        f"Expected route '{expected}', got '{actual}'",
    )
