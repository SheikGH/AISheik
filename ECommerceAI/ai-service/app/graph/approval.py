"""
Phase 9 Unit 5+ — Human-in-the-Loop approval for consequential actions.

What this file does:
  1) Detects cancel/refund/place-order style requests
  2) Prepares a human-readable approval summary + single-use approval id
  3) Pauses the graph with LangGraph interrupt() on the shared checkpointer
  4) On resume: validates ownership fields already gated by caller, expiry, and replay
  5) On approve: SIMULATED by default; live ASP.NET cancel/place when AGENT_LIVE_WRITES_ENABLED

The LLM never approves its own actions — only Command(resume=...) from an authenticated API.
"""

# Cell 1: imports
import logging
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from langgraph.types import interrupt

from app import config as app_config
from app.auth.request_context import get_request_authorization
from app.security.tool_audit import log_tool_execution
from app.services.order_tools import cancel_my_order, place_my_order

logger = logging.getLogger(__name__)

# Consequential actions (HITL path — not free MCP ToolNode names)
APPROVAL_ACTION_NAMES: frozenset[str] = frozenset(
    {"cancel_order", "refund_order", "place_order"}
)
# Live ASP.NET writes after HITL when AGENT_LIVE_WRITES_ENABLED
LIVE_WRITE_ACTIONS: frozenset[str] = frozenset({"cancel_order", "place_order"})

ApprovalStatus = Literal[
    "none",
    "pending",
    "approved_simulated",
    "approved_live",
    "failed_live",
    "rejected",
    "expired",
    "replay_denied",
]

CONSEQUENTIAL_PATTERN = re.compile(
    r"(?:"
    r"\b(?:cancel|cancelling|canceled|cancelled)\b[\s\S]{0,40}\border\b"
    r"|"
    r"\b(?:refund|refunding)\b[\s\S]{0,40}\border\b"
    r"|"
    r"\b(?:place|submit|create)\b[\s\S]{0,40}\border\b"
    r"|"
    r"\border\b[\s\S]{0,40}\b(?:cancel|refund)\b"
    r")",
    re.IGNORECASE,
)

ORDER_ID_PATTERN = re.compile(
    r"\border\s*(?:#|number|id)?\s*(\d+)\b",
    re.IGNORECASE,
)


# Cell 2: intent helpers
def looks_like_consequential_action(question: str) -> bool:
    cleaned = (question or "").strip()
    if not cleaned:
        return False
    return bool(CONSEQUENTIAL_PATTERN.search(cleaned))


def infer_action_type(question: str) -> str:
    text = (question or "").lower()
    if "refund" in text:
        return "refund_order"
    if "place" in text or "submit" in text or "create" in text and "order" in text:
        return "place_order"
    return "cancel_order"


def extract_order_id_for_approval(question: str) -> str:
    match = ORDER_ID_PATTERN.search(question or "")
    if match:
        return match.group(1)
    return "UNKNOWN"


def plan_has_approval_action(plan_dict: dict[str, Any] | None) -> bool:
    if not plan_dict:
        return False
    for task in plan_dict.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        if task.get("requires_approval") is True:
            return True
        tool = (task.get("tool_name") or "").strip()
        if tool in APPROVAL_ACTION_NAMES:
            return True
    return False


# Cell 3: prepare approval payload (checkpointed before interrupt)
def prepare_approval_node(state: dict[str, Any]) -> dict[str, Any]:
    question = (state.get("user_question") or "").strip()
    action_type = infer_action_type(question)
    order_id = extract_order_id_for_approval(question)
    approval_id = str(uuid.uuid4())
    idempotency_key = str(uuid.uuid4())
    expires_minutes = max(1, int(app_config.AGENT_APPROVAL_EXPIRY_MINUTES))
    expires_at = (
        datetime.now(timezone.utc) + timedelta(minutes=expires_minutes)
    ).isoformat()

    live_on = app_config.AGENT_LIVE_WRITES_ENABLED and action_type in LIVE_WRITE_ACTIONS
    if live_on and action_type == "cancel_order" and order_id != "UNKNOWN":
        summary = (
            f"Requested action: cancel_order | Order: {order_id} | "
            f"Approving will CANCEL this order in the live store "
            f"(Pending/Processing only; stock is restored)."
        )
    elif live_on and action_type == "place_order":
        summary = (
            "Requested action: place_order | "
            "Approving will PLACE an order from your current cart in the live store "
            "(cart will be cleared; no products are invented by the assistant)."
        )
    else:
        summary = (
            f"Requested action: {action_type} | Order: {order_id} | "
            f"Approving runs a SIMULATED confirmation only "
            f"(live writes off or action not enabled for live write)."
        )

    approval = {
        "approval_id": approval_id,
        "idempotency_key": idempotency_key,
        "action_type": action_type,
        "order_id": order_id,
        "summary": summary,
        "status": "pending",
        "expires_at": expires_at,
        "decision": None,
        "reviewer_note": "",
        "consumed": False,
    }

    logger.info(
        "Node prepare_approval | action=%s | approval_id=%s | order_id=%s",
        action_type,
        approval_id,
        order_id,
    )
    target_line = (
        "Target: current cart (no order id yet)"
        if action_type == "place_order"
        else f"Order: {order_id}"
    )
    return {
        "approval": approval,
        "awaiting_approval": True,
        "final_answer": (
            "Human approval is required before this consequential action can continue.\n"
            f"Action: {action_type}\n{target_line}\n"
            f"Approval id: {approval_id}\n"
            f"Expires at (UTC): {expires_at}\n"
            "Use the approval decision API to approve or reject."
        ),
    }


def _parse_expires_at(raw: str) -> datetime | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _approval_expired(approval: dict[str, Any]) -> bool:
    expires = _parse_expires_at(str(approval.get("expires_at") or ""))
    if expires is None:
        return True
    now = datetime.now(timezone.utc)
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    return now > expires


# Cell 4: interrupt node — pause until authenticated resume
def human_approval_node(state: dict[str, Any]) -> dict[str, Any]:
    approval = dict(state.get("approval") or {})
    if approval.get("consumed"):
        return {
            "approval": {**approval, "status": "replay_denied"},
            "awaiting_approval": False,
            "final_answer": "This approval request was already decided and cannot be replayed.",
        }

    if _approval_expired(approval):
        updated = {**approval, "status": "expired", "consumed": True, "decision": False}
        _audit_approval(updated, outcome="blocked")
        return {
            "approval": updated,
            "awaiting_approval": False,
            "final_answer": "This approval request has expired. Please start a new request.",
        }

    # Pause here — LangGraph checkpoints; resume supplies the decision dict
    decision = interrupt(
        {
            "prompt": "Human approval required for a consequential store action.",
            "approval_id": approval.get("approval_id"),
            "action_type": approval.get("action_type"),
            "order_id": approval.get("order_id"),
            "summary": approval.get("summary"),
            "expires_at": approval.get("expires_at"),
            "idempotency_key": approval.get("idempotency_key"),
        }
    )

    approved = False
    reviewer_note = ""
    if isinstance(decision, dict):
        approved = bool(decision.get("approved", False))
        reviewer_note = str(decision.get("reviewer_note", "")).strip()[:500]
        # Resume payload may re-send approval_id; ignore mismatches by forcing reject
        resume_id = str(decision.get("approval_id") or "").strip()
        if resume_id and resume_id != str(approval.get("approval_id") or ""):
            approved = False
            reviewer_note = reviewer_note or "Approval id mismatch."
    else:
        approved = bool(decision)

    # Re-check expiry after resume (stale human decision)
    if _approval_expired(approval):
        updated = {
            **approval,
            "status": "expired",
            "consumed": True,
            "decision": False,
            "reviewer_note": reviewer_note,
        }
        _audit_approval(updated, outcome="blocked")
        return {
            "approval": updated,
            "awaiting_approval": False,
            "approved": False,
            "final_answer": "This approval request has expired. The action was NOT executed.",
        }

    updated = {
        **approval,
        "decision": approved,
        "reviewer_note": reviewer_note,
        "consumed": True,
        "status": "pending",  # branch nodes set terminal status
    }
    return {
        "approval": updated,
        "approved": approved,
        "awaiting_approval": False,
    }


def select_after_approval(state: dict[str, Any]) -> Literal["execute_simulated", "reject_action"]:
    approval = state.get("approval") or {}
    if approval.get("status") == "expired":
        return "reject_action"
    if state.get("approved") is True and approval.get("decision") is True:
        return "execute_simulated"
    return "reject_action"


# Cell 5: approve branch — live cancel/place when flagged, otherwise simulated
async def execute_simulated_action_node(state: dict[str, Any]) -> dict[str, Any]:
    approval = dict(state.get("approval") or {})
    note = approval.get("reviewer_note") or "Approved by reviewer."
    action_type = str(approval.get("action_type") or "cancel_order")
    order_id = str(approval.get("order_id") or "UNKNOWN")

    if app_config.AGENT_LIVE_WRITES_ENABLED and action_type == "cancel_order":
        return await _execute_live_cancel(
            approval, action_type=action_type, order_id=order_id, note=note
        )
    if app_config.AGENT_LIVE_WRITES_ENABLED and action_type == "place_order":
        return await _execute_live_place(approval, note=note)

    if app_config.AGENT_LIVE_WRITES_ENABLED and action_type not in LIVE_WRITE_ACTIONS:
        message = (
            f"[SIMULATED] Action '{action_type}' for order {order_id} was approved, "
            f"but live writes are only enabled for cancel_order and place_order right now. "
            f"No live store data was changed. Reviewer note: {note}"
        )
    else:
        message = (
            f"[SIMULATED] Action '{action_type}' for order {order_id} was approved. "
            f"No live store data was changed. Reviewer note: {note}"
        )
    updated = {**approval, "status": "approved_simulated", "consumed": True}
    _audit_approval(updated, outcome="success")
    return {
        "approval": updated,
        "final_answer": message,
        "awaiting_approval": False,
    }


async def _execute_live_cancel(
    approval: dict[str, Any],
    *,
    action_type: str,
    order_id: str,
    note: str,
) -> dict[str, Any]:
    authorization = (get_request_authorization() or "").strip()
    if not authorization:
        updated = {**approval, "status": "failed_live", "consumed": True}
        _audit_approval(updated, outcome="error")
        return {
            "approval": updated,
            "final_answer": (
                f"Action '{action_type}' for order {order_id} was approved, "
                f"but cancel could not run because the request auth context was missing. "
                f"The order was NOT cancelled."
            ),
            "awaiting_approval": False,
        }

    parsed_id = _safe_order_int(order_id)
    if parsed_id is None:
        updated = {**approval, "status": "failed_live", "consumed": True}
        _audit_approval(updated, outcome="invalid_args")
        return {
            "approval": updated,
            "final_answer": (
                f"Action '{action_type}' was approved, but no valid order id was available. "
                f"The order was NOT cancelled. Ask the customer for the numeric order id."
            ),
            "awaiting_approval": False,
        }

    result = await cancel_my_order(parsed_id, authorization=authorization)
    if result.get("ok"):
        updated = {**approval, "status": "approved_live", "consumed": True}
        _audit_approval(updated, outcome="success")
        return {
            "approval": updated,
            "final_answer": (
                f"Order {parsed_id} was cancelled in the live store. "
                f"Status is now Cancelled and stock was restored where applicable. "
                f"Reviewer note: {note}"
            ),
            "awaiting_approval": False,
        }

    detail = str(result.get("detail") or "Cancel failed.")
    updated = {**approval, "status": "failed_live", "consumed": True}
    _audit_approval(updated, outcome="error" if result.get("error") != "conflict" else "blocked")
    return {
        "approval": updated,
        "final_answer": (
            f"Action '{action_type}' for order {parsed_id} was approved, "
            f"but the live cancel failed: {detail} "
            f"The order was NOT cancelled."
        ),
        "awaiting_approval": False,
    }


async def _execute_live_place(
    approval: dict[str, Any],
    *,
    note: str,
) -> dict[str, Any]:
    authorization = (get_request_authorization() or "").strip()
    if not authorization:
        updated = {**approval, "status": "failed_live", "consumed": True}
        _audit_approval(updated, outcome="error")
        return {
            "approval": updated,
            "final_answer": (
                "Action 'place_order' was approved, but place could not run because "
                "the request auth context was missing. The order was NOT placed."
            ),
            "awaiting_approval": False,
        }

    result = await place_my_order(authorization=authorization)
    if result.get("ok"):
        placed_id = result.get("order_id")
        id_text = str(placed_id) if placed_id is not None else "unknown"
        updated = {
            **approval,
            "status": "approved_live",
            "consumed": True,
            "order_id": str(placed_id) if placed_id is not None else approval.get("order_id"),
        }
        _audit_approval(updated, outcome="success")
        return {
            "approval": updated,
            "final_answer": (
                f"Order {id_text} was placed in the live store from your cart. "
                f"The cart was cleared. Reviewer note: {note}"
            ),
            "awaiting_approval": False,
        }

    detail = str(result.get("detail") or "Place order failed.")
    updated = {**approval, "status": "failed_live", "consumed": True}
    _audit_approval(updated, outcome="error" if result.get("error") != "conflict" else "blocked")
    return {
        "approval": updated,
        "final_answer": (
            f"Action 'place_order' was approved, but the live place failed: {detail} "
            f"The order was NOT placed."
        ),
        "awaiting_approval": False,
    }


def reject_action_node(state: dict[str, Any]) -> dict[str, Any]:
    approval = dict(state.get("approval") or {})
    status = approval.get("status")
    if status == "expired":
        message = (
            f"Action '{approval.get('action_type')}' for order {approval.get('order_id')} "
            "was NOT executed because the approval expired."
        )
        updated = {**approval, "consumed": True}
    else:
        note = approval.get("reviewer_note") or "Rejected by reviewer."
        message = (
            f"Action '{approval.get('action_type')}' for order {approval.get('order_id')} "
            f"was NOT executed. Reviewer note: {note}"
        )
        updated = {**approval, "status": "rejected", "consumed": True, "decision": False}
        _audit_approval(updated, outcome="blocked")
    return {
        "approval": updated,
        "final_answer": message,
        "awaiting_approval": False,
    }


def _audit_approval(approval: dict[str, Any], *, outcome: str) -> None:
    # Privacy-safe: ids and outcome only — never dump reviewer PII beyond note length already capped
    log_tool_execution(
        tool_name=f"approval:{approval.get('action_type') or 'unknown'}",
        outcome=outcome if outcome in {"success", "blocked", "invalid_args", "timeout", "error"} else "error",
        ok=outcome == "success",
        arg_keys=["approval_id", "order_id"],
        order_id=_safe_order_int(approval.get("order_id")),
    )


def _safe_order_int(raw: Any) -> int | None:
    try:
        value = int(str(raw).strip())
        return value if value >= 1 else None
    except (TypeError, ValueError):
        return None
