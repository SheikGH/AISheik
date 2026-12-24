"""
Structured MCP / order tool execution audit (Phase 3).

Logs success, blocked, invalid, timeout, and failed outcomes.
Never logs raw tool arguments, order JSON, JWTs, emails, or credentials.
Audit failures must never break tool execution.
"""

# Cell 1: imports
import logging
from typing import Any

from app.auth.request_context import (
    get_request_conversation_id,
    get_request_correlation_id,
    get_request_user_id,
)

logger = logging.getLogger(__name__)

# Cell 2: allowed outcome labels
TOOL_OUTCOMES = frozenset({"success", "blocked", "invalid_args", "timeout", "error"})


# Cell 3: write one structured audit line (never raises to callers)
def log_tool_execution(
    *,
    tool_name: str,
    outcome: str,
    ok: bool,
    arg_keys: list[str] | None = None,
    order_id: int | None = None,
    page: int | None = None,
    page_size: int | None = None,
    duration_ms: float | None = None,
) -> None:
    # Step 1: wrap everything so logging bugs cannot break tools
    try:
        # Step 2: normalize outcome label
        safe_outcome = outcome if outcome in TOOL_OUTCOMES else "error"
        keys = sorted({str(key) for key in (arg_keys or []) if str(key).strip()})

        # Step 3: read trusted request context (ids only — never tokens or emails)
        user_id = get_request_user_id() or ""
        correlation_id = get_request_correlation_id() or ""
        conversation_id = get_request_conversation_id() or ""

        # Step 4: build a single structured message (no raw args / payloads)
        parts = [
            "event=mcp_tool_execution",
            f"tool={tool_name}",
            f"outcome={safe_outcome}",
            f"ok={str(bool(ok)).lower()}",
            f"user_id={user_id or '-'}",
            f"correlation_id={correlation_id or '-'}",
            f"conversation_id={conversation_id or '-'}",
            f"arg_keys={','.join(keys) if keys else '-'}",
        ]
        if order_id is not None:
            parts.append(f"order_id={order_id}")
        if page is not None:
            parts.append(f"page={page}")
        if page_size is not None:
            parts.append(f"page_size={page_size}")
        if duration_ms is not None:
            parts.append(f"duration_ms={duration_ms:.1f}")

        message = " | ".join(parts)

        # Step 5: successes at INFO; everything else at WARNING
        if safe_outcome == "success" and ok:
            logger.info(message)
        else:
            logger.warning(message)
    except Exception:
        # Step 6: never raise — audit is best-effort
        try:
            logger.debug("Tool audit logging failed", exc_info=True)
        except Exception:
            pass


# Cell 4: pick safe audit fields from cleaned tool args (ids / paging only)
def audit_fields_from_cleaned_args(tool_name: str, cleaned_args: dict[str, Any] | None) -> dict[str, Any]:
    # Step 1: nothing cleaned yet
    if not cleaned_args:
        return {"arg_keys": []}

    # Step 2: always expose key names only
    fields: dict[str, Any] = {"arg_keys": list(cleaned_args.keys())}

    # Step 3: include only non-sensitive numeric paging / order id fields
    if tool_name == "get_my_order_by_id" and "order_id" in cleaned_args:
        fields["order_id"] = cleaned_args["order_id"]
    if tool_name == "get_my_orders":
        if "page" in cleaned_args:
            fields["page"] = cleaned_args["page"]
        if "page_size" in cleaned_args:
            fields["page_size"] = cleaned_args["page_size"]

    # Step 4: return the safe subset
    return fields
