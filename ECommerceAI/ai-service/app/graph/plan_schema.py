"""
Structured AgentPlan schemas for Phase 9 Unit 2–3.

What this file does:
  1) Defines AgentTask — one step in a business workflow plan
  2) Defines AgentPlan — validated structured output from the planner LLM
  3) Lists which tool names the planner is allowed to mention (read-only allowlist)
  4) Defines ToolArgsDecision + task execution lifecycle statuses (Unit 3)

Unit 2 plans only. Unit 3 may execute allowlisted read-only tools named in a valid plan.
"""

# Cell 1: imports
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.mcp_client import ALL_APPROVED_TOOLS
from app.services.order_tools import APPROVED_ORDER_TOOLS


# Cell 2: tool names the planner may reference (must match live allowlists; no writes)
# Why import ALL_APPROVED_TOOLS: the planner must not invent cancel_order / place_order / SQL / shell.
PLANNER_ALLOWED_TOOLS: frozenset[str] = frozenset(ALL_APPROVED_TOOLS)

PlanStatus = Literal["none", "valid", "needs_clarification", "invalid", "failed"]

# Unit 3 lifecycle for one planned task / tool attempt
TaskExecutionStatus = Literal[
    "available",
    "selected",
    "started",
    "succeeded",
    "failed",
    "denied",
    "skipped",
]

ExecutionStatus = Literal["none", "completed", "partial", "failed", "skipped", "clarification"]


# Cell 3: one planned task (structured LLM output)
class AgentTask(BaseModel):
    """One ordered step toward the user's business goal."""

    id: str = Field(
        description="Stable task id such as t1 or task_1. Used by depends_on.",
        min_length=1,
        max_length=32,
    )
    description: str = Field(
        description="Short plain-English description of what this task does.",
        min_length=1,
        max_length=400,
    )
    tool_name: str | None = Field(
        default=None,
        description=(
            "Optional approved read-only tool for this task, or null when the step is "
            "reasoning / presenting results only. Never invent tools."
        ),
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Task ids that must finish before this task may start.",
    )
    requires_clarification: bool = Field(
        default=False,
        description="True when this task cannot be planned without more user information.",
    )
    requires_approval: bool = Field(
        default=False,
        description=(
            "True when this task is a consequential action that needs human approval "
            "(cancel/refund/place). After approval: simulated by default; live cancel/place when AGENT_LIVE_WRITES_ENABLED."
        ),
    )


# Cell 4: full plan object returned by the structured planner
class AgentPlan(BaseModel):
    """Structured business-goal plan. Not an execution receipt."""

    goal: str = Field(
        description="Restatement of the user's requested outcome in one short sentence.",
        min_length=1,
        max_length=500,
    )
    intent: str = Field(
        default="",
        description="Short intent label, e.g. order_lookup_and_alternatives.",
        max_length=120,
    )
    tasks: list[AgentTask] = Field(
        default_factory=list,
        description="Ordered tasks. Prefer fewer tasks. Use depends_on for sequencing.",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when the goal cannot be planned without asking the user a question.",
    )
    clarification_question: str = Field(
        default="",
        description="One clear question to ask the user when needs_clarification is true.",
        max_length=500,
    )
    unsupported_reason: str = Field(
        default="",
        description=(
            "If the goal needs capabilities outside the approved read-only tools, "
            "explain that briefly instead of inventing tools."
        ),
        max_length=500,
    )


# Cell 5: Unit 3 — structured argument binder output (not part of AgentPlan)
class ToolArgsDecision(BaseModel):
    """Candidate tool arguments for one planned task. Always re-validated before invoke."""

    task_id: str = Field(description="Task id from the validated plan.")
    tool_name: str = Field(description="Exact approved tool name from the plan task.")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Only keys allowed for this tool. Never include user_id or customer_id. "
            "Do not invent order_id values; omit them if unknown."
        ),
    )
    can_bind: bool = Field(
        default=True,
        description="False when required arguments cannot be resolved without guessing.",
    )
    clarification_question: str = Field(
        default="",
        description="Ask the user when can_bind is false.",
        max_length=500,
    )


# Cell 6: helpers for docs/tests
def planner_allowed_tool_names() -> frozenset[str]:
    return PLANNER_ALLOWED_TOOLS


def order_tool_names() -> frozenset[str]:
    return frozenset(APPROVED_ORDER_TOOLS)
