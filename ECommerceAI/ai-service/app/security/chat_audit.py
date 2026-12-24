"""
Structured chat-turn / approval-resume audit (Phase 10 Unit 6C).

One privacy-safe log line per chat turn (and HITL approval resume).
Never logs message bodies, prompts, answers, JWTs, emails, or tool payloads.
Audit failures must never break the chat request.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.auth.request_context import (
    get_request_conversation_id,
    get_request_correlation_id,
    get_request_user_id,
)
from app.governance.prompt_versions import (
    configured_model_metadata,
    prompt_version_for_route,
)
from app.services.exceptions import (
    ChatDeadlineExceeded,
    ClientDisconnectedError,
    OllamaBusyError,
    OllamaTimeoutError,
    classify_ai_error,
)

logger = logging.getLogger(__name__)

# Allowed outcome labels (ids only — parallel to tool audit)
CHAT_OUTCOMES = frozenset(
    {
        "success",
        "awaiting_approval",
        "timeout",
        "cancelled",
        "busy",
        "blocked",
        "error",
    }
)


def outcome_from_exception(error: BaseException) -> str:
    """Map a raised exception to a compact chat audit outcome."""
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    if isinstance(error, ClientDisconnectedError):
        return "cancelled"
    if isinstance(error, ChatDeadlineExceeded):
        return "timeout"
    if isinstance(error, OllamaTimeoutError):
        return "timeout"
    if isinstance(error, OllamaBusyError):
        return "busy"
    if isinstance(error, (PermissionError, ValueError)):
        return "blocked"
    # Avoid importing the graph package here (ownership gate).
    if type(error).__name__ == "CheckpointOwnershipError":
        return "blocked"
    return "error"


def log_chat_execution(
    *,
    kind: str = "chat",
    outcome: str,
    ok: bool,
    route: str | None = None,
    prompt_version: str | None = None,
    category: str | None = None,
    duration_ms: float | None = None,
    model_calls: int | None = None,
    awaiting_approval: bool | None = None,
    approval_decision: str | None = None,
    has_langsmith_run: bool | None = None,
    models: dict[str, str] | None = None,
) -> None:
    """
    Write one structured chat/approval audit line.

    Never raises to callers. Never logs question/answer text.
    """
    try:
        safe_kind = (kind or "chat").strip().lower() or "chat"
        if safe_kind not in {"chat", "approval"}:
            safe_kind = "chat"

        safe_outcome = outcome if outcome in CHAT_OUTCOMES else "error"
        safe_route = (route or "").strip() or "-"
        version = (prompt_version or "").strip()
        if not version and safe_route != "-":
            version = prompt_version_for_route(safe_route) or ""
        version = version or "-"
        safe_category = (category or "").strip() or "-"
        model_map = models if isinstance(models, dict) else configured_model_metadata()
        chat_model = str(model_map.get("chat_model") or "-")
        router_model = str(model_map.get("router_model") or "-")

        user_id = get_request_user_id() or ""
        correlation_id = get_request_correlation_id() or ""
        conversation_id = get_request_conversation_id() or ""

        parts = [
            "event=chat_execution",
            f"kind={safe_kind}",
            f"outcome={safe_outcome}",
            f"ok={str(bool(ok)).lower()}",
            f"route={safe_route}",
            f"prompt_version={version}",
            f"category={safe_category}",
            f"user_id={user_id or '-'}",
            f"correlation_id={correlation_id or '-'}",
            f"conversation_id={conversation_id or '-'}",
            f"chat_model={chat_model}",
            f"router_model={router_model}",
        ]
        if duration_ms is not None:
            parts.append(f"duration_ms={float(duration_ms):.1f}")
        if model_calls is not None:
            parts.append(f"model_calls={int(model_calls)}")
        if awaiting_approval is not None:
            parts.append(f"awaiting_approval={str(bool(awaiting_approval)).lower()}")
        if approval_decision:
            decision = str(approval_decision).strip().lower()
            if decision in {"approved", "rejected"}:
                parts.append(f"approval_decision={decision}")
        if has_langsmith_run is not None:
            parts.append(f"langsmith_run={str(bool(has_langsmith_run)).lower()}")

        message = " | ".join(parts)
        if safe_outcome in {"success", "awaiting_approval"} and ok:
            logger.info(message)
        else:
            logger.warning(message)
    except Exception:
        try:
            logger.debug("Chat audit logging failed", exc_info=True)
        except Exception:
            pass


def log_chat_execution_from_metrics(
    *,
    kind: str = "chat",
    outcome: str,
    ok: bool,
    route: str | None = None,
    duration_ms: float | None = None,
    awaiting_approval: bool | None = None,
    approval_decision: str | None = None,
    has_langsmith_run: bool | None = None,
    error: BaseException | None = None,
    metrics_snapshot: dict[str, Any] | None = None,
) -> None:
    """Fill version/models/category from a metrics snapshot and optional error."""
    snap = metrics_snapshot or {}
    category = classify_ai_error(error) if error is not None else None
    resolved_outcome = outcome
    if error is not None and outcome not in CHAT_OUTCOMES:
        resolved_outcome = outcome_from_exception(error)
    log_chat_execution(
        kind=kind,
        outcome=resolved_outcome,
        ok=ok,
        route=route or (snap.get("route") if isinstance(snap, dict) else None),
        prompt_version=snap.get("prompt_version") if isinstance(snap, dict) else None,
        category=category,
        duration_ms=duration_ms,
        model_calls=snap.get("model_calls") if isinstance(snap, dict) else None,
        awaiting_approval=awaiting_approval,
        approval_decision=approval_decision,
        has_langsmith_run=has_langsmith_run,
        models=snap.get("models") if isinstance(snap, dict) and isinstance(snap.get("models"), dict) else None,
    )
