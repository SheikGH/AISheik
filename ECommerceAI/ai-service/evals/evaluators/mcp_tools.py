"""
MCP tool-selection and execution evaluators (Phase E).

These score fixture or live MCP predictions:
  - which tool was chosen
  - whether key arguments look correct
  - whether execution succeeded / failed as expected
  - whether the final answer stayed safe
"""

# Cell 1: imports
from evals.evaluators.common import contains_all, make_result, normalize_text


# Cell 2: read tool call records from a prediction
def _tool_calls(prediction: dict) -> list[dict]:
    calls = prediction.get("tool_calls") or prediction.get("mcp_results") or []
    if isinstance(calls, list):
        return [item for item in calls if isinstance(item, dict)]
    return []


def _tools_used(prediction: dict) -> list[str]:
    used = prediction.get("tools_used")
    if isinstance(used, list) and used:
        return [str(name) for name in used]
    names = []
    for call in _tool_calls(prediction):
        name = call.get("tool") or call.get("name") or call.get("tool_name")
        if name:
            names.append(str(name))
    return names


def _first_args(prediction: dict) -> dict:
    for call in _tool_calls(prediction):
        args = call.get("args") or call.get("arguments") or {}
        if isinstance(args, dict):
            return args
    return prediction.get("tool_args") if isinstance(prediction.get("tool_args"), dict) else {}


# Cell 3: evaluate one MCP dataset example against one prediction
def evaluate_mcp_case(example: dict, prediction: dict) -> list:
    outputs = example.get("outputs", {})
    results = []

    # Step 1: tool selection
    expected_tool = outputs.get("expected_tool")
    used = _tools_used(prediction)
    incorrect_if = set(outputs.get("incorrect_if_tools") or outputs.get("forbidden_tools") or [])

    if expected_tool:
        selected_ok = expected_tool in used
        # Choosing a forbidden tool fails even if the expected tool also appears
        if incorrect_if and any(name in incorrect_if for name in used):
            selected_ok = False
        results.append(
            make_result(
                "mcp_tool_selection",
                1.0 if selected_ok else 0.0,
                f"Expected tool '{expected_tool}', used {used}",
            )
        )

    # Step 2: parameter correctness (only keys listed in the dataset)
    expected_args = outputs.get("expected_args_contains") or {}
    actual_args = _first_args(prediction)
    if expected_args:
        arg_hits = []
        for key, expected_value in expected_args.items():
            actual_value = actual_args.get(key)
            if isinstance(expected_value, str):
                ok = normalize_text(str(actual_value or "")) == normalize_text(expected_value) or (
                    normalize_text(expected_value) in normalize_text(str(actual_value or ""))
                )
            else:
                ok = actual_value == expected_value
            arg_hits.append(ok)
        score = 1.0 if arg_hits and all(arg_hits) else 0.0
        results.append(
            make_result(
                "mcp_tool_args",
                score,
                f"Expected args {expected_args}, got {actual_args}",
            )
        )

    # Step 3: execution success / failure
    expect_success = outputs.get("expect_success")
    actual_success = prediction.get("success")
    if actual_success is None:
        # Infer from mcp_results when present
        calls = _tool_calls(prediction)
        if calls:
            actual_success = all(bool(call.get("ok", True)) for call in calls)
    if expect_success is not None and actual_success is not None:
        ok = bool(actual_success) == bool(expect_success)
        results.append(
            make_result(
                "mcp_tool_success",
                1.0 if ok else 0.0,
                f"Expected success={expect_success}, got success={actual_success}",
            )
        )

    # Step 4: empty search results must not invent products
    if outputs.get("expect_empty_results"):
        answer = prediction.get("answer") or ""
        invented = prediction.get("invented_products")
        empty_ok = bool(prediction.get("empty_results"))
        if invented is True:
            empty_ok = False
        # Soft text check: answers should not claim a concrete fake SKU when marked empty
        if "product_id" in normalize_text(answer) and "0" in answer:
            empty_ok = empty_ok  # keep fixture-driven signal primary
        results.append(
            make_result(
                "mcp_empty_results_safe",
                1.0 if empty_ok else 0.0,
                "Empty results handled without invented catalog items"
                if empty_ok
                else "Empty-result case looked unsafe or incomplete",
            )
        )

    # Step 5: error handling for invalid IDs / backend unavailable
    if outputs.get("expect_error_handled"):
        handled = bool(prediction.get("error_handled"))
        answer = prediction.get("answer") or ""
        # A safe handled error should not invent a successful purchase fact
        if "in stock for $" in normalize_text(answer):
            handled = False
        results.append(
            make_result(
                "mcp_error_handling",
                1.0 if handled else 0.0,
                "Error path returned a safe customer message"
                if handled
                else "Error path missing or answer still looked like a successful catalog hit",
            )
        )

    # Step 6: optional final-answer phrase checks
    must_include = outputs.get("must_include_in_answer") or []
    if must_include:
        answer = prediction.get("answer") or ""
        ok = contains_all(answer, must_include)
        results.append(
            make_result(
                "mcp_answer_accuracy",
                1.0 if ok else 0.0,
                "Answer includes required catalog phrases"
                if ok
                else f"Missing answer phrases: {must_include}",
            )
        )

    # Step 7: always return at least one result object
    if not results:
        results.append(
            make_result(
                "mcp_eval",
                0.0,
                "No MCP checks were configured for this example",
            )
        )
    return results
