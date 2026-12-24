"""
Deterministic AgentPlan validation (Phase 9 Unit 2).

What this file does:
  1) Checks task ids, limits, dependencies, and cycles without calling an LLM
  2) Rejects unknown / write / invented tool names
  3) Treats incomplete or invalid model output as an unsuccessful plan

The validator never executes tools and never trusts the LLM for authorization.
"""

# Cell 1: imports
import re
from dataclasses import dataclass

from app import config as app_config
from app.graph.approval import APPROVAL_ACTION_NAMES
from app.graph.plan_schema import PLANNER_ALLOWED_TOOLS, AgentPlan, AgentTask, PlanStatus
from app import config as app_config

# Task ids must be simple tokens so depends_on references stay unambiguous
TASK_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")


# Cell 2: validation result (plain object — easy to assert in tests)
@dataclass(frozen=True)
class PlanValidationResult:
    status: PlanStatus
    plan: AgentPlan | None
    errors: tuple[str, ...]
    clarification_question: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "valid"

    @property
    def needs_clarification(self) -> bool:
        return self.status == "needs_clarification"


# Cell 3: public entry — validate a parsed AgentPlan
def validate_agent_plan(
    plan: AgentPlan | None,
    *,
    max_tasks: int | None = None,
    allowed_tools: frozenset[str] | None = None,
) -> PlanValidationResult:
    # Step 1: missing / non-plan output is never "valid"
    if plan is None:
        return PlanValidationResult(
            status="invalid",
            plan=None,
            errors=("Structured plan output was missing or unusable.",),
        )

    if not isinstance(plan, AgentPlan):
        return PlanValidationResult(
            status="invalid",
            plan=None,
            errors=("Structured plan output was not an AgentPlan.",),
        )

    # Step 2: clarification-first plans are accepted when they include a real question
    clarification = (plan.clarification_question or "").strip()
    if plan.needs_clarification:
        if not clarification:
            return PlanValidationResult(
                status="invalid",
                plan=plan,
                errors=("needs_clarification is true but clarification_question is empty.",),
            )
        return PlanValidationResult(
            status="needs_clarification",
            plan=plan,
            errors=(),
            clarification_question=clarification,
        )

    # Step 3: collect deterministic structural errors
    errors: list[str] = []
    task_limit = max_tasks if max_tasks is not None else app_config.AGENT_PLAN_MAX_TASKS
    tools = allowed_tools if allowed_tools is not None else PLANNER_ALLOWED_TOOLS

    goal = (plan.goal or "").strip()
    if not goal:
        errors.append("Plan goal must be a non-empty string.")

    tasks = list(plan.tasks or [])
    if not tasks:
        # Unsupported goals should use clarification or unsupported_reason — not an empty "valid" plan
        unsupported = (plan.unsupported_reason or "").strip()
        if unsupported:
            return PlanValidationResult(
                status="needs_clarification",
                plan=plan,
                errors=(),
                clarification_question=(
                    clarification
                    or f"I cannot complete that request with the approved tools. {unsupported}"
                ),
            )
        errors.append("Plan must include at least one task when clarification is not required.")

    if len(tasks) > task_limit:
        errors.append(f"Plan has {len(tasks)} tasks; maximum allowed is {task_limit}.")

    errors.extend(_validate_tasks(tasks, allowed_tools=tools))

    if errors:
        return PlanValidationResult(
            status="invalid",
            plan=plan,
            errors=tuple(errors),
        )

    return PlanValidationResult(status="valid", plan=plan, errors=())


# Cell 4: task-level checks (ids, tools, deps, cycles)
def _validate_tasks(
    tasks: list[AgentTask],
    *,
    allowed_tools: frozenset[str],
) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    id_list: list[str] = []

    for index, task in enumerate(tasks):
        label = f"tasks[{index}]"
        task_id = (task.id or "").strip()
        if not task_id:
            errors.append(f"{label}.id is required.")
            continue
        if not TASK_ID_PATTERN.match(task_id):
            errors.append(
                f"{label}.id '{task_id}' must match {TASK_ID_PATTERN.pattern}."
            )
        if task_id in seen_ids:
            errors.append(f"Duplicate task id '{task_id}'.")
        seen_ids.add(task_id)
        id_list.append(task_id)

        if not (task.description or "").strip():
            errors.append(f"{label}.description is required.")

        tool_name = task.tool_name
        if tool_name is not None:
            cleaned_tool = str(tool_name).strip()
            if not cleaned_tool:
                errors.append(f"{label}.tool_name must be null or a non-empty tool name.")
            else:
                approval_ok = (
                    app_config.AGENT_HITL_ENABLED
                    and cleaned_tool in APPROVAL_ACTION_NAMES
                )
                if cleaned_tool not in allowed_tools and not approval_ok:
                    errors.append(
                        f"{label}.tool_name '{cleaned_tool}' is not an approved read-only tool."
                    )

        depends_on = list(task.depends_on or [])
        if len(depends_on) != len(set(depends_on)):
            errors.append(f"{label}.depends_on contains duplicate ids.")
        for dep in depends_on:
            dep_id = (dep or "").strip()
            if not dep_id:
                errors.append(f"{label}.depends_on contains an empty id.")
                continue
            if dep_id == task_id:
                errors.append(f"{label} cannot depend on itself ('{task_id}').")

    known_ids = set(id_list)
    for index, task in enumerate(tasks):
        task_id = (task.id or "").strip()
        for dep in task.depends_on or []:
            dep_id = (dep or "").strip()
            if dep_id and dep_id not in known_ids:
                errors.append(
                    f"tasks[{index}].depends_on references unknown task id '{dep_id}'."
                )

    if _has_dependency_cycle(tasks):
        errors.append("Plan task dependencies contain a cycle.")

    return errors


# Cell 5: cycle detection on depends_on edges (task waits for each dependency)
def _has_dependency_cycle(tasks: list[AgentTask]) -> bool:
    # Step 1: build adjacency: task_id -> dependency ids
    graph: dict[str, list[str]] = {}
    for task in tasks:
        task_id = (task.id or "").strip()
        if not task_id:
            continue
        graph[task_id] = [
            (dep or "").strip()
            for dep in (task.depends_on or [])
            if (dep or "").strip()
        ]

    # Step 2: DFS colors — gray = visiting (back-edge means a cycle)
    white, gray, black = 0, 1, 2
    color = {node: white for node in graph}

    def visit(node: str) -> bool:
        color[node] = gray
        for dep in graph.get(node, []):
            if dep not in color:
                continue
            if color[dep] == gray:
                return True
            if color[dep] == white and visit(dep):
                return True
        color[node] = black
        return False

    return any(color[node] == white and visit(node) for node in graph)
