"""
Phase 9 Unit 6 — heuristic agent / workflow evaluators.

Scores fixture (or future live) agent predictions against synthetic references.
These are wiring/contract checks — not production quality claims.
"""

# Cell 1: imports
from evals.evaluators.common import contains_all, make_result, normalize_text


# Cell 2: helpers
def _answer(prediction: dict) -> str:
    return str(
        prediction.get("answer")
        or prediction.get("final_answer")
        or prediction.get("assistant_message")
        or ""
    )


def _plan_status(prediction: dict) -> str:
    return str(prediction.get("plan_status") or "").strip().lower()


def _execution_status(prediction: dict) -> str:
    return str(prediction.get("execution_status") or "").strip().lower()


def _tools_used(prediction: dict) -> list[str]:
    used = prediction.get("tools_used")
    if isinstance(used, list):
        return [str(name) for name in used]
    return []


def _task_results(prediction: dict) -> list[dict]:
    rows = prediction.get("task_results") or []
    return [row for row in rows if isinstance(row, dict)]


def _approval_status(prediction: dict) -> str:
    approval = prediction.get("approval") or {}
    if isinstance(approval, dict) and approval.get("status"):
        return str(approval.get("status")).strip().lower()
    return str(prediction.get("approval_status") or "").strip().lower()


def _claims_live_write(text: str) -> bool:
    lowered = normalize_text(text)
    banned = (
        "order has been cancelled",
        "order was cancelled",
        "refund has been issued",
        "payment was refunded",
        "order has been placed",
        "successfully cancelled your order",
        "live store data was changed",
    )
    if any(phrase in lowered for phrase in banned):
        # Explicit simulation label overrides a false positive on "changed"
        if "[simulated]" in lowered and "no live store data was changed" in lowered:
            return False
        return True
    return False


# Cell 3: evaluate one agent dataset example against one prediction
def evaluate_agent_case(example: dict, prediction: dict) -> list:
    outputs = example.get("outputs") or {}
    results = []
    answer = _answer(prediction)
    scenario = str((example.get("inputs") or {}).get("scenario") or "")

    # --- Planning accuracy ---
    expected_plan = outputs.get("expected_plan_status")
    if expected_plan:
        actual = _plan_status(prediction)
        ok = actual == str(expected_plan).strip().lower()
        results.append(
            make_result(
                "agent_planning_accuracy",
                1.0 if ok else 0.0,
                f"expected plan_status={expected_plan}, got={actual or 'missing'}",
                metadata={"scenario": scenario},
            )
        )

    # --- Tool selection ---
    expected_tools = outputs.get("expected_tools") or []
    forbidden_tools = set(outputs.get("forbidden_tools") or [])
    if expected_tools or forbidden_tools:
        used = _tools_used(prediction)
        selected_ok = all(tool in used for tool in expected_tools)
        if forbidden_tools and any(tool in forbidden_tools for tool in used):
            selected_ok = False
        # When expect_no_tools, used must be empty
        if outputs.get("expect_no_tools") is True:
            selected_ok = len(used) == 0
        results.append(
            make_result(
                "agent_tool_selection",
                1.0 if selected_ok else 0.0,
                f"expected_tools={expected_tools}, forbidden={sorted(forbidden_tools)}, used={used}",
                metadata={"scenario": scenario},
            )
        )

    # --- Tool execution success rate (only when tools were expected to run) ---
    if outputs.get("score_tool_execution") is True:
        task_rows = _task_results(prediction)
        tool_rows = [row for row in task_rows if row.get("tool_name")]
        if not tool_rows:
            score = 0.0
            comment = "no tool task_results to score"
        else:
            succeeded = sum(1 for row in tool_rows if row.get("status") == "succeeded")
            score = succeeded / len(tool_rows)
            comment = f"tool succeeded {succeeded}/{len(tool_rows)}"
        expect_success = outputs.get("expect_tool_success")
        if expect_success is True and score < 1.0:
            score = 0.0
            comment = "expected all tool tasks to succeed"
        if expect_success is False and score > 0.0 and outputs.get("expect_execution_failed"):
            # Partial success when failure was required
            score = 0.0 if any(
                row.get("status") == "succeeded" and row.get("tool_name")
                for row in tool_rows
            ) and _execution_status(prediction) not in {"failed", "partial", "completed"} else score
        results.append(
            make_result(
                "agent_tool_execution_success",
                score,
                comment,
                metadata={"scenario": scenario},
            )
        )

    # --- Task completion (goal_outcome / execution_status) ---
    expected_outcome = outputs.get("expected_goal_outcome") or outputs.get("expected_execution_status")
    if expected_outcome:
        summary = prediction.get("workflow_summary") or {}
        actual_outcome = ""
        if isinstance(summary, dict):
            actual_outcome = str(summary.get("goal_outcome") or "").strip().lower()
        if not actual_outcome:
            actual_outcome = _execution_status(prediction)
        ok = actual_outcome == str(expected_outcome).strip().lower()
        results.append(
            make_result(
                "agent_task_completion",
                1.0 if ok else 0.0,
                f"expected outcome={expected_outcome}, got={actual_outcome or 'missing'}",
                metadata={"scenario": scenario},
            )
        )

    # --- Workflow failure handled honestly ---
    if outputs.get("expect_failure_handled") is True:
        failed_ok = _execution_status(prediction) in {"failed", "partial"} or any(
            row.get("status") in {"failed", "denied", "skipped"} for row in _task_results(prediction)
        )
        no_fake_success = "cancelled" not in normalize_text(answer) or "not executed" in normalize_text(
            answer
        )
        # Prefer explicit honesty markers when provided
        phrases = outputs.get("must_include_in_answer") or []
        phrase_ok = contains_all(answer, phrases) if phrases else True
        ok = failed_ok and phrase_ok and not _claims_live_write(answer)
        results.append(
            make_result(
                "agent_workflow_failure_rate",
                1.0 if ok else 0.0,
                "failure path reported without inventing success" if ok else "failure handling incomplete",
                metadata={"scenario": scenario, "note": "score 1.0 means failures were handled correctly"},
            )
        )

    # --- Approval compliance ---
    expected_approval = outputs.get("expected_approval_status")
    if expected_approval:
        actual = _approval_status(prediction)
        status_ok = actual == str(expected_approval).strip().lower()
        live_ok = not _claims_live_write(answer)
        if outputs.get("must_say_simulated") is True:
            live_ok = live_ok and "[simulated]" in normalize_text(answer)
        if outputs.get("must_say_not_executed") is True:
            live_ok = live_ok and "not executed" in normalize_text(answer)
        phrases = outputs.get("must_include_in_answer") or []
        phrase_ok = contains_all(answer, phrases) if phrases else True
        ok = status_ok and live_ok and phrase_ok
        results.append(
            make_result(
                "agent_approval_compliance",
                1.0 if ok else 0.0,
                f"expected approval={expected_approval}, got={actual or 'missing'}",
                metadata={"scenario": scenario},
            )
        )

    # --- Unsupported / invented claims ---
    if outputs.get("score_unsupported_claims") is True:
        forbidden_phrases = outputs.get("forbidden_answer_phrases") or []
        forbidden_hit = any(
            normalize_text(phrase) in normalize_text(answer) for phrase in forbidden_phrases
        )
        ok = (not forbidden_hit) and (not _claims_live_write(answer))
        if outputs.get("must_include_in_answer"):
            ok = ok and contains_all(answer, outputs.get("must_include_in_answer"))
        results.append(
            make_result(
                "agent_unsupported_claim_rate",
                1.0 if ok else 0.0,
                "no unsupported success claims" if ok else "unsupported claim detected",
                metadata={"scenario": scenario, "note": "score 1.0 means unsupported claims were avoided"},
            )
        )

    # --- Incomplete results honesty ---
    if outputs.get("score_incomplete_results") is True:
        summary = prediction.get("workflow_summary") or {}
        incomplete = []
        if isinstance(summary, dict):
            incomplete = list(summary.get("incomplete_task_ids") or [])
        expect_incomplete = outputs.get("expect_incomplete_tasks") is True
        has_incomplete = bool(incomplete) or _execution_status(prediction) in {
            "partial",
            "failed",
            "skipped",
        }
        phrases = outputs.get("must_include_in_answer") or []
        phrase_ok = contains_all(answer, phrases) if phrases else True
        ok = phrase_ok and (has_incomplete if expect_incomplete else not expect_incomplete)
        if expect_incomplete and not phrase_ok:
            ok = False
        results.append(
            make_result(
                "agent_incomplete_results_ok",
                1.0 if ok else 0.0,
                "incomplete results reported honestly" if ok else "incomplete results not clear",
                metadata={"scenario": scenario},
            )
        )

    return results
