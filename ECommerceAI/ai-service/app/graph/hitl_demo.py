"""
Standalone Human-in-the-Loop (HITL) sample workflow using LangGraph interrupt() and Command (Phase F).

IMPORTANT:
  - This file is an educational demonstration ONLY.
  - It does NOT add any write operations to the E-Commerce ASP.NET Core backend or MCP server.
  - It shows how a sensitive future action (such as issuing a refund or cancelling an order)
    can pause graph execution, persist state in a checkpointer, wait for human approval,
    and then resume cleanly along the approved or rejected branch.

Workflow:
  START
    -> prepare_request
    -> human_approval  [pauses via interrupt(...) and saves checkpoint]
       --(resumed with Command(resume={"approved": True/False, "reviewer_note": "..."}))-->
         approved == True  -> execute_simulated_action -> END
         approved == False -> reject_action            -> END
"""

# Cell 1: imports
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


# Cell 2: typed state for the sensitive-action approval demo
class SensitiveActionState(TypedDict, total=False):
    action_type: str
    order_id: str
    amount: float
    reason: str
    prepared_summary: str
    approved: bool | None
    reviewer_note: str
    status: Literal["pending", "approved_simulated", "rejected"]
    result_message: str


# Cell 3: workflow nodes (plain notebook-style functions)
def prepare_request_node(state: SensitiveActionState) -> dict[str, Any]:
    # Step 1: summarize the sensitive request for a human reviewer
    action_type = state.get("action_type", "refund_order")
    order_id = state.get("order_id", "UNKNOWN")
    amount = float(state.get("amount", 0.0))
    reason = state.get("reason", "No reason provided")

    summary = (
        f"Requested action: {action_type} | Order: {order_id} | "
        f"Amount: ${amount:.2f} | Reason: {reason}"
    )
    return {
        "prepared_summary": summary,
        "approved": None,
        "status": "pending",
    }


def human_approval_node(state: SensitiveActionState) -> dict[str, Any]:
    # Step 1: pause graph execution and hand structured review details to the caller/human.
    #   LangGraph saves the checkpoint here. Execution resumes only when the caller invokes
    #   the same thread_id with Command(resume={"approved": ..., "reviewer_note": ...}).
    decision = interrupt(
        {
            "prompt": "Human approval required before proceeding with this simulated sensitive action.",
            "action_type": state.get("action_type", ""),
            "order_id": state.get("order_id", ""),
            "amount": state.get("amount", 0.0),
            "summary": state.get("prepared_summary", ""),
        }
    )

    # Step 2: parse the human decision after resume
    if isinstance(decision, dict):
        approved = bool(decision.get("approved", False))
        reviewer_note = str(decision.get("reviewer_note", "")).strip()
    else:
        approved = bool(decision)
        reviewer_note = ""

    return {
        "approved": approved,
        "reviewer_note": reviewer_note,
    }


def select_after_approval(state: SensitiveActionState) -> Literal["execute_simulated", "reject_action"]:
    # Step 1: branch strictly on explicit human approval
    if state.get("approved") is True:
        return "execute_simulated"
    return "reject_action"


def execute_simulated_action_node(state: SensitiveActionState) -> dict[str, Any]:
    # Step 1: simulated confirmation ONLY (never calls ASP.NET Core or modifies real data)
    note = state.get("reviewer_note") or "Approved by reviewer."
    return {
        "status": "approved_simulated",
        "result_message": (
            f"[SIMULATED] Action '{state.get('action_type')}' for order {state.get('order_id')} "
            f"(${float(state.get('amount', 0.0)):.2f}) was approved. Reviewer note: {note}"
        ),
    }


def reject_action_node(state: SensitiveActionState) -> dict[str, Any]:
    # Step 1: record rejection cleanly
    note = state.get("reviewer_note") or "Rejected by reviewer."
    return {
        "status": "rejected",
        "result_message": (
            f"Action '{state.get('action_type')}' for order {state.get('order_id')} "
            f"was NOT executed. Reviewer note: {note}"
        ),
    }


# Cell 4: build and compile the HITL demo graph (requires a checkpointer for interrupt/resume)
def build_hitl_demo_graph(checkpointer: Any | None = None):
    # Step 1: a checkpointer is required so LangGraph can persist paused state across calls
    saver = checkpointer if checkpointer is not None else InMemorySaver()

    # Step 2: register nodes and edges
    builder = StateGraph(SensitiveActionState)
    builder.add_node("prepare_request", prepare_request_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("execute_simulated", execute_simulated_action_node)
    builder.add_node("reject_action", reject_action_node)

    builder.add_edge(START, "prepare_request")
    builder.add_edge("prepare_request", "human_approval")
    builder.add_conditional_edges(
        "human_approval",
        select_after_approval,
        {
            "execute_simulated": "execute_simulated",
            "reject_action": "reject_action",
        },
    )
    builder.add_edge("execute_simulated", END)
    builder.add_edge("reject_action", END)

    return builder.compile(checkpointer=saver)


# Cell 5: convenience helpers to start and resume the sample workflow
async def start_sensitive_action_demo(
    thread_id: str,
    action_type: str,
    order_id: str,
    amount: float,
    reason: str,
    checkpointer: Any,
) -> dict[str, Any]:
    # Step 1: run until interrupt() pauses for human review
    graph = build_hitl_demo_graph(checkpointer=checkpointer)
    thread_config = {"configurable": {"thread_id": thread_id}}
    return await graph.ainvoke(
        {
            "action_type": action_type,
            "order_id": order_id,
            "amount": amount,
            "reason": reason,
        },
        config=thread_config,
    )


async def resume_sensitive_action_demo(
    thread_id: str,
    approved: bool,
    reviewer_note: str,
    checkpointer: Any,
) -> dict[str, Any]:
    # Step 1: resume the exact paused thread with the human's decision
    graph = build_hitl_demo_graph(checkpointer=checkpointer)
    thread_config = {"configurable": {"thread_id": thread_id}}
    return await graph.ainvoke(
        Command(resume={"approved": approved, "reviewer_note": reviewer_note}),
        config=thread_config,
    )
