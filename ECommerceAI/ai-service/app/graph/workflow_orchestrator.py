"""
Phase 9 Unit 4 — multi-step business workflow orchestration.

What this file does:
  1) Schedules AgentPlan tasks with a ready-queue (dependency-aware, not list-order-only)
  2) Reuses Unit 3 select/bind/execute_approved_tool gates
  3) Deduplicates identical successful tool+args calls within one turn
  4) Stops politely when the chat work deadline is nearly exhausted
  5) Builds a workflow_summary (completed vs incomplete)

HITL pause/resume lives in `approval.py` / `workflow.resume_approval_graph` (Unit 5).
Does not implement live write tools.
"""

# Cell 1: imports
import json
import logging
from typing import Any

from langchain_core.tools import BaseTool

from app import config as app_config
from app.graph.agent_executor import (
    ArgsBinderFn,
    ToolRunnerFn,
    _public_task_result,
    execute_one_planned_task,
    summarize_execution_status,
)
from app.graph.plan_schema import AgentPlan, AgentTask, ExecutionStatus
from app.observability.deadline import remaining_work_seconds

logger = logging.getLogger(__name__)

# Leave a little headroom so the last tool can still finish under clamp_timeout
_DEADLINE_STOP_SECONDS = 1.0


# Cell 2: DAG helpers
def validate_workflow_dag(tasks: list[AgentTask]) -> tuple[bool, str]:
    ids = [(task.id or "").strip() for task in tasks]
    if any(not task_id for task_id in ids):
        return False, "Every task needs a non-empty id."
    if len(ids) != len(set(ids)):
        return False, "Duplicate task ids are not allowed."

    known = set(ids)
    for task in tasks:
        for dep in task.depends_on or []:
            dep_id = (dep or "").strip()
            if not dep_id:
                return False, "Empty depends_on entry is not allowed."
            if dep_id not in known:
                return False, f"Unknown dependency '{dep_id}'."
            if dep_id == (task.id or "").strip():
                return False, f"Task '{task.id}' cannot depend on itself."

    graph = {
        (task.id or "").strip(): [
            (dep or "").strip() for dep in (task.depends_on or []) if (dep or "").strip()
        ]
        for task in tasks
    }
    white, gray, black = 0, 1, 2
    color = {node: white for node in graph}

    def visit(node: str) -> bool:
        color[node] = gray
        for dep in graph.get(node, []):
            if color.get(dep, black) == gray:
                return True
            if color.get(dep, black) == white and visit(dep):
                return True
        color[node] = black
        return False

    if any(color[node] == white and visit(node) for node in graph):
        return False, "Task dependencies contain a cycle."
    return True, ""


def _deps_satisfied(task: AgentTask, results_by_id: dict[str, dict[str, Any]]) -> bool:
    for dep in task.depends_on or []:
        dep_id = (dep or "").strip()
        if not dep_id:
            continue
        prior = results_by_id.get(dep_id)
        if prior is None or prior.get("status") != "succeeded":
            return False
    return True


def _ready_tasks(
    pending: list[AgentTask],
    results_by_id: dict[str, dict[str, Any]],
) -> list[AgentTask]:
    # Preserve original plan order among currently ready tasks
    return [task for task in pending if _deps_satisfied(task, results_by_id)]


def _extract_validated_facts(record: dict[str, Any]) -> dict[str, Any]:
    facts: dict[str, Any] = {
        "tool_name": record.get("tool_name"),
        "has_output": bool(record.get("has_output")),
    }
    text = str(record.get("raw_text") or "")
    if not text:
        return facts
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return facts
    if not isinstance(parsed, dict):
        return facts

    for key in ("Id", "id", "order_id", "OrderId"):
        if key in parsed:
            try:
                value = int(parsed[key])
                if value >= 1:
                    facts["order_id"] = value
                    break
            except (TypeError, ValueError):
                pass

    items = parsed.get("items") or parsed.get("Items") or parsed.get("orders")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        first = items[0]
        for key in ("Id", "id", "order_id", "OrderId"):
            if key in first and "order_id" not in facts:
                try:
                    value = int(first[key])
                    if value >= 1:
                        facts["order_id"] = value
                except (TypeError, ValueError):
                    pass
        name = first.get("name") or first.get("Name") or first.get("productName")
        if isinstance(name, str) and name.strip():
            facts["product_name"] = name.strip()[:120]

    products = parsed.get("products") or parsed.get("Products")
    if isinstance(products, list) and products and isinstance(products[0], dict):
        name = products[0].get("name") or products[0].get("Name")
        if isinstance(name, str) and name.strip():
            facts["product_name"] = name.strip()[:120]
    return facts


def build_workflow_summary(
    plan: AgentPlan,
    task_results: list[dict[str, Any]],
    *,
    execution_status: str,
    clarification_question: str = "",
    blocked_reason: str = "",
) -> dict[str, Any]:
    completed = [
        str(item.get("task_id"))
        for item in task_results
        if item.get("status") == "succeeded"
    ]
    incomplete = [
        str(item.get("task_id"))
        for item in task_results
        if item.get("status") != "succeeded"
    ]
    goal_outcome = execution_status
    if clarification_question.strip():
        goal_outcome = "needs_clarification"
    return {
        "goal": (plan.goal or "").strip(),
        "goal_outcome": goal_outcome,
        "completed_task_ids": completed,
        "incomplete_task_ids": incomplete,
        "blocked_reason": blocked_reason or "",
        "clarification_question": clarification_question.strip(),
        "execution_status": execution_status,
    }


def format_workflow_summary(summary: dict[str, Any], task_results: list[dict[str, Any]]) -> str:
    lines = [
        f"Goal: {summary.get('goal') or ''}".rstrip(),
        f"Outcome: {summary.get('goal_outcome') or summary.get('execution_status')}",
        "",
        "Completed:",
    ]
    completed_ids = summary.get("completed_task_ids") or []
    incomplete_ids = summary.get("incomplete_task_ids") or []
    by_id = {str(item.get("task_id")): item for item in task_results}

    if not completed_ids:
        lines.append("- (none)")
    for task_id in completed_ids:
        item = by_id.get(task_id) or {}
        tool = item.get("tool_name") or "none"
        detail = item.get("detail_code") or ""
        lines.append(f"- [{task_id}] tool={tool} → succeeded ({detail})")
        if item.get("output_preview"):
            preview = str(item["output_preview"]).replace("\n", " ")[:240]
            lines.append(f"  confirmed result: {preview}")

    lines.append("")
    lines.append("Incomplete:")
    if not incomplete_ids:
        lines.append("- (none)")
    for task_id in incomplete_ids:
        item = by_id.get(task_id) or {}
        tool = item.get("tool_name") or "none"
        status = item.get("status")
        detail = item.get("detail_code") or ""
        lines.append(f"- [{task_id}] tool={tool} → {status} ({detail})")

    blocked = (summary.get("blocked_reason") or "").strip()
    clarification = (summary.get("clarification_question") or "").strip()
    if blocked:
        lines.append("")
        lines.append(f"Blocked: {blocked}")
    if clarification:
        lines.append("")
        lines.append(clarification)
    lines.append("")
    lines.append("Only confirmed tool results were used. No business facts were invented.")
    return "\n".join(lines)


# Cell 3: main orchestrator
async def run_workflow_orchestrator(
    plan: AgentPlan,
    *,
    user_question: str,
    tools_by_name: dict[str, BaseTool],
    roles: tuple[str, ...] | list[str] | None = None,
    authorization: str | None = None,
    user_id: str | None = None,
    conversation_id: str | None = None,
    args_binder_fn: ArgsBinderFn | None = None,
    tool_runner_fn: ToolRunnerFn | None = None,
    max_tool_calls: int | None = None,
    max_workflow_steps: int | None = None,
) -> dict[str, Any]:
    tasks = list(plan.tasks or [])
    ok_dag, dag_error = validate_workflow_dag(tasks)
    if not ok_dag:
        summary = build_workflow_summary(
            plan,
            [],
            execution_status="failed",
            blocked_reason=dag_error,
        )
        return {
            "task_results": [],
            "tools_used": [],
            "mcp_results": [],
            "execution_status": "failed",
            "clarification_question": dag_error,
            "workflow_summary": summary,
            "validated_outputs": {},
        }

    tool_limit = max_tool_calls if max_tool_calls is not None else app_config.AGENT_MAX_TOOL_CALLS
    step_limit = (
        max_workflow_steps
        if max_workflow_steps is not None
        else app_config.AGENT_MAX_WORKFLOW_STEPS
    )

    pending = list(tasks)
    task_results: list[dict[str, Any]] = []
    results_by_id: dict[str, dict[str, Any]] = {}
    tools_used: list[str] = []
    mcp_results: list[dict[str, Any]] = []
    validated_outputs: dict[str, dict[str, Any]] = {}
    success_cache: dict[str, dict[str, Any]] = {}
    clarification = ""
    blocked_reason = ""
    tool_calls = 0
    steps = 0
    stop_scheduling = False

    while pending and not stop_scheduling:
        remaining = remaining_work_seconds()
        if remaining is not None and remaining <= _DEADLINE_STOP_SECONDS:
            blocked_reason = "deadline_exhausted"
            break

        if steps >= step_limit:
            blocked_reason = "workflow_step_limit"
            break

        ready = _ready_tasks(pending, results_by_id)
        if not ready:
            break

        task = ready[0]
        pending = [item for item in pending if (item.id or "").strip() != (task.id or "").strip()]
        steps += 1

        # Count only real tool invokes against AGENT_MAX_TOOL_CALLS
        will_need_tool = bool((task.tool_name or "").strip())
        if will_need_tool and tool_calls >= tool_limit:
            record = {
                "task_id": task.id,
                "tool_name": task.tool_name,
                "status": "skipped",
                "detail_code": "tool_call_limit",
                "has_output": False,
                "output_preview": "",
            }
            task_results.append(record)
            results_by_id[task.id] = record
            continue

        record = await execute_one_planned_task(
            task,
            user_question=user_question,
            tools_by_name=tools_by_name,
            prior_results=task_results,
            roles=roles,
            authorization=authorization,
            user_id=user_id,
            conversation_id=conversation_id,
            args_binder_fn=args_binder_fn,
            tool_runner_fn=tool_runner_fn,
            success_cache=success_cache,
        )

        # Count only real tool runner invokes (reuse / denied / bind failures do not)
        if will_need_tool and record.get("detail_code") in {"success", "tool_failed"}:
            tool_calls += 1

        task_results.append(record)
        results_by_id[task.id] = record

        if record.get("status") == "succeeded" and record.get("tool_name"):
            if record.get("detail_code") != "reused_prior_result":
                tools_used.append(str(record["tool_name"]))
                mcp_results.append(
                    {
                        "tool": record["tool_name"],
                        "ok": True,
                        "task_id": record["task_id"],
                        "content": record.get("content") or "",
                        "raw_text": record.get("raw_text") or "",
                    }
                )
            validated_outputs[str(task.id)] = _extract_validated_facts(record)

        if record.get("clarification_question") and not clarification:
            clarification = str(record["clarification_question"])
            stop_scheduling = True
            blocked_reason = blocked_reason or "needs_clarification"

    for task in pending:
        detail = blocked_reason or "prerequisite_not_succeeded"
        if detail == "needs_clarification":
            detail = "stopped_for_clarification"
        record = {
            "task_id": task.id,
            "tool_name": task.tool_name,
            "status": "skipped",
            "detail_code": detail,
            "has_output": False,
            "output_preview": "",
        }
        task_results.append(record)
        results_by_id[task.id] = record

    execution_status: ExecutionStatus = summarize_execution_status(task_results)
    if blocked_reason in {"deadline_exhausted", "workflow_step_limit"}:
        if any(item.get("status") == "succeeded" and item.get("tool_name") for item in task_results):
            if execution_status == "completed":
                execution_status = "partial"
        elif execution_status not in {"clarification"}:
            execution_status = "failed"

    summary = build_workflow_summary(
        plan,
        task_results,
        execution_status=execution_status,
        clarification_question=clarification,
        blocked_reason=blocked_reason,
    )

    logger.info(
        "Workflow orchestrator | status=%s | completed=%s | incomplete=%s | tools_used=%s",
        execution_status,
        len(summary["completed_task_ids"]),
        len(summary["incomplete_task_ids"]),
        tools_used,
    )

    return {
        "task_results": [_public_task_result(item) for item in task_results],
        "tools_used": tools_used,
        "mcp_results": mcp_results,
        "execution_status": execution_status,
        "clarification_question": clarification,
        "workflow_summary": summary,
        "validated_outputs": validated_outputs,
    }
