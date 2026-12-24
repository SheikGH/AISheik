"""
Ownership-scoped order tools bound inside ai-service (not the anonymous MCP catalog).

Identity comes from the authenticated principal / closed-over user_id only.
customer_id and user_id tool arguments are rejected. HTTP calls reuse the inbound
internal Authorization header against ASP.NET /api/ai-internal/orders.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app import config
from app.auth.request_context import get_request_correlation_id, get_request_user_id

logger = logging.getLogger(__name__)

APPROVED_ORDER_TOOLS = frozenset({"get_my_orders", "get_my_order_by_id"})
# HITL-only writes — never registered on the free MCP/agent ToolNode path
HITL_WRITE_ORDER_TOOLS = frozenset({"cancel_my_order", "place_my_order"})
ORDER_MAX_PAGE_SIZE = 50
FORBIDDEN_IDENTITY_ARGS = frozenset({"customer_id", "user_id", "CustomerId", "UserId"})
ORDER_TOOL_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "get_my_orders": frozenset({"page", "page_size"}),
    "get_my_order_by_id": frozenset({"order_id"}),
    "cancel_my_order": frozenset({"order_id"}),
    "place_my_order": frozenset(),
}

# Fields removed from LLM-facing order JSON (ownership still enforced by ASP.NET)
_ORDER_LLM_DROP_KEYS = frozenset(
    {
        "CustomerId",
        "customerId",
        "customer_id",
        "Email",
        "email",
        "Phone",
        "phone",
        "FullName",
        "fullName",
        "full_name",
    }
)


class GetMyOrdersArgs(BaseModel):
    page: int = Field(default=1, description="Page number (1-based).")
    page_size: int = Field(default=10, description="Page size (max 50).")


class GetMyOrderByIdArgs(BaseModel):
    order_id: int = Field(description="Numeric order id owned by the authenticated customer.")


def validate_order_tool_arguments(tool_name: str, raw_args: Any) -> tuple[dict | None, str | None]:
    # Lazy import avoids a circular dependency with mcp_client.execute_approved_tool.
    from app.services.mcp_client import parse_positive_int, reject_unexpected_argument_keys

    args = {} if raw_args is None else raw_args
    if not isinstance(args, dict):
        return None, "Tool arguments must be a JSON object."

    for key in args:
        if key in FORBIDDEN_IDENTITY_ARGS:
            return None, (
                f"{key} is not accepted. Order identity is bound from the authenticated user only."
            )

    allowed = ORDER_TOOL_ALLOWED_KEYS.get(tool_name)
    if allowed is None:
        return None, f"Tool '{tool_name}' is not an approved order tool."
    unexpected_error = reject_unexpected_argument_keys(args, allowed)
    if unexpected_error:
        return None, unexpected_error

    if tool_name == "get_my_orders":
        page, err = parse_positive_int(args.get("page", 1), "page", allow_none=False)
        if err:
            return None, err
        page_size, err = parse_positive_int(args.get("page_size", 10), "page_size", allow_none=False)
        if err:
            return None, err
        if page_size is not None and page_size > ORDER_MAX_PAGE_SIZE:
            return None, f"page_size cannot exceed {ORDER_MAX_PAGE_SIZE}."
        return {"page": page, "page_size": page_size}, None

    if tool_name in {"get_my_order_by_id", "cancel_my_order"}:
        order_id, err = parse_positive_int(args.get("order_id"), "order_id", allow_none=False)
        if err:
            return None, err
        return {"order_id": order_id}, None

    if tool_name == "place_my_order":
        # Cart-bound place: no client args; identity from JWT only.
        return {}, None

    return None, f"Tool '{tool_name}' is not an approved order tool."


def _normalize_authorization(authorization: str) -> str:
    value = authorization.strip()
    if value.lower().startswith("bearer "):
        return value
    return f"Bearer {value}"


async def _get_json(path: str, *, authorization: str, params: dict[str, Any] | None = None) -> str:
    url = f"{config.BACKEND_API_BASE_URL.rstrip('/')}{path}"
    headers = {"Authorization": _normalize_authorization(authorization), "Accept": "application/json"}
    correlation_id = get_request_correlation_id()
    if correlation_id:
        headers["X-Correlation-ID"] = correlation_id
    timeout = config.BACKEND_API_TIMEOUT_SECONDS

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(url, headers=headers, params=params)

    if response.status_code == 404:
        return '{"error":"not_found","detail":"Order was not found for this customer."}'

    if response.status_code in {401, 403}:
        logger.warning("Order tool unauthorized | status=%s path=%s", response.status_code, path)
        return '{"error":"unauthorized","detail":"Order lookup is not allowed for this caller."}'

    if response.status_code >= 400:
        logger.warning("Order tool backend error | status=%s path=%s", response.status_code, path)
        return '{"error":"backend_error","detail":"Could not load order data right now."}'

    text = response.text.strip()
    return text or "{}"


async def cancel_my_order(
    order_id: int,
    *,
    authorization: str,
) -> dict[str, Any]:
    """
    HITL-only live cancel against ASP.NET POST /api/ai-internal/orders/{id}/cancel.
    Returns a structured result — never invents success.
    """
    cleaned, err = validate_order_tool_arguments("cancel_my_order", {"order_id": order_id})
    if err or cleaned is None:
        return {
            "ok": False,
            "error": "invalid_arguments",
            "detail": err or "Invalid cancel arguments.",
            "status_code": None,
        }

    path = f"/api/ai-internal/orders/{cleaned['order_id']}/cancel"
    url = f"{config.BACKEND_API_BASE_URL.rstrip('/')}{path}"
    headers = {
        "Authorization": _normalize_authorization(authorization),
        "Accept": "application/json",
    }
    correlation_id = get_request_correlation_id()
    if correlation_id:
        headers["X-Correlation-ID"] = correlation_id

    try:
        async with httpx.AsyncClient(timeout=config.BACKEND_API_TIMEOUT_SECONDS) as client:
            response = await client.post(url, headers=headers)
    except httpx.TimeoutException:
        logger.warning("Order cancel timed out | path=%s", path)
        return {
            "ok": False,
            "error": "timeout",
            "detail": "The cancel request timed out before the store confirmed.",
            "status_code": None,
        }
    except httpx.HTTPError as exc:
        logger.warning("Order cancel transport error | path=%s | err=%s", path, type(exc).__name__)
        return {
            "ok": False,
            "error": "transport_error",
            "detail": "Could not reach the store API to cancel the order.",
            "status_code": None,
        }

    if response.status_code == 200:
        body = (response.text or "").strip() or "{}"
        return {
            "ok": True,
            "error": None,
            "detail": "Order cancelled.",
            "status_code": 200,
            "raw_text": minimize_order_payload_for_llm(body),
        }

    detail = "Could not cancel this order."
    error = "backend_error"
    if response.status_code == 404:
        error = "not_found"
        detail = "Order was not found for this customer."
    elif response.status_code in {401, 403}:
        error = "unauthorized"
        detail = "Cancel is not allowed for this caller."
    elif response.status_code == 409:
        error = "conflict"
        detail = "This order cannot be cancelled in its current status."
        try:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("detail"):
                detail = str(payload["detail"])
        except Exception:
            pass

    logger.warning(
        "Order cancel failed | status=%s path=%s error=%s",
        response.status_code,
        path,
        error,
    )
    return {
        "ok": False,
        "error": error,
        "detail": detail,
        "status_code": response.status_code,
    }


async def place_my_order(*, authorization: str) -> dict[str, Any]:
    """
    HITL-only live place against ASP.NET POST /api/ai-internal/orders.
    Places the caller's current cart only — never invents line items.
    """
    cleaned, err = validate_order_tool_arguments("place_my_order", {})
    if err or cleaned is None:
        return {
            "ok": False,
            "error": "invalid_arguments",
            "detail": err or "Invalid place-order arguments.",
            "status_code": None,
        }

    path = "/api/ai-internal/orders"
    url = f"{config.BACKEND_API_BASE_URL.rstrip('/')}{path}"
    headers = {
        "Authorization": _normalize_authorization(authorization),
        "Accept": "application/json",
    }
    correlation_id = get_request_correlation_id()
    if correlation_id:
        headers["X-Correlation-ID"] = correlation_id

    try:
        async with httpx.AsyncClient(timeout=config.BACKEND_API_TIMEOUT_SECONDS) as client:
            response = await client.post(url, headers=headers)
    except httpx.TimeoutException:
        logger.warning("Order place timed out | path=%s", path)
        return {
            "ok": False,
            "error": "timeout",
            "detail": "The place-order request timed out before the store confirmed.",
            "status_code": None,
        }
    except httpx.HTTPError as exc:
        logger.warning("Order place transport error | path=%s | err=%s", path, type(exc).__name__)
        return {
            "ok": False,
            "error": "transport_error",
            "detail": "Could not reach the store API to place the order.",
            "status_code": None,
        }

    if response.status_code in {200, 201}:
        body = (response.text or "").strip() or "{}"
        order_id = None
        try:
            payload = json.loads(body)
            if isinstance(payload, dict):
                order_id = payload.get("Id") or payload.get("id")
        except (json.JSONDecodeError, TypeError):
            order_id = None
        return {
            "ok": True,
            "error": None,
            "detail": "Order placed.",
            "status_code": response.status_code,
            "order_id": order_id,
            "raw_text": minimize_order_payload_for_llm(body),
        }

    detail = "Could not place this order."
    error = "backend_error"
    if response.status_code in {401, 403}:
        error = "unauthorized"
        detail = "Place order is not allowed for this caller."
    elif response.status_code == 409:
        error = "conflict"
        detail = "The cart is empty or the order could not be placed due to stock/availability."
        try:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("detail"):
                detail = str(payload["detail"])
        except Exception:
            pass

    logger.warning(
        "Order place failed | status=%s path=%s error=%s",
        response.status_code,
        path,
        error,
    )
    return {
        "ok": False,
        "error": error,
        "detail": detail,
        "status_code": response.status_code,
    }


def build_order_tools(*, authorization: str, user_id: str) -> list[BaseTool]:
    """
    Build per-request StructuredTools closed over the inbound Authorization header.
    user_id is required for fail-closed registration; ASP.NET still binds CustomerId from the JWT.
    """
    if not authorization or not authorization.strip():
        return []
    if not user_id or not str(user_id).strip():
        return []

    auth = authorization.strip()
    bound_user_id = str(user_id).strip()

    async def get_my_orders(page: int = 1, page_size: int = 10) -> str:
        cleaned, err = validate_order_tool_arguments(
            "get_my_orders",
            {"page": page, "page_size": page_size},
        )
        if err or cleaned is None:
            return f'{{"error":"invalid_arguments","detail":"{err}"}}'
        # Identity is never taken from tool args; bound_user_id is for audit/fail-closed only.
        _ = bound_user_id
        return await _get_json(
            "/api/ai-internal/orders",
            authorization=auth,
            params={"page": cleaned["page"], "pageSize": cleaned["page_size"]},
        )

    async def get_my_order_by_id(order_id: int) -> str:
        cleaned, err = validate_order_tool_arguments(
            "get_my_order_by_id",
            {"order_id": order_id},
        )
        if err or cleaned is None:
            return f'{{"error":"invalid_arguments","detail":"{err}"}}'
        _ = bound_user_id
        return await _get_json(
            f"/api/ai-internal/orders/{cleaned['order_id']}",
            authorization=auth,
        )

    return [
        StructuredTool.from_function(
            coroutine=get_my_orders,
            name="get_my_orders",
            description=(
                "List the authenticated customer's own orders (paged). "
                "Do not pass customer_id or user_id."
            ),
            args_schema=GetMyOrdersArgs,
        ),
        StructuredTool.from_function(
            coroutine=get_my_order_by_id,
            name="get_my_order_by_id",
            description=(
                "Get one order by id if it belongs to the authenticated customer. "
                "Do not pass customer_id or user_id."
            ),
            args_schema=GetMyOrderByIdArgs,
        ),
    ]


def minimize_order_payload_for_llm(raw_text: str) -> str:
    """
    Drop customer-identifying fields from order JSON before the model sees it.
    Non-JSON / error strings are returned unchanged.
    """
    # Step 1: empty stays empty
    text = (raw_text or "").strip()
    if not text:
        return text

    # Step 2: only rewrite JSON objects/arrays
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text

    # Step 3: recursively strip drop-keys
    def strip_fields(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: strip_fields(child)
                for key, child in value.items()
                if key not in _ORDER_LLM_DROP_KEYS
            }
        if isinstance(value, list):
            return [strip_fields(child) for child in value]
        return value

    # Step 4: serialize minimized payload
    return json.dumps(strip_fields(data), ensure_ascii=False)


def format_order_tool_result(tool_name: str, raw_output: Any) -> str:
    from app.services.mcp_client import extract_tool_text, wrap_untrusted_tool_data

    raw_text = extract_tool_text(raw_output)
    if not raw_text:
        return "The order tool returned an empty response."
    # Why minimize: CustomerId is not needed for answers; keep ownership server-side only.
    safe_text = minimize_order_payload_for_llm(raw_text)
    return wrap_untrusted_tool_data(tool_name, safe_text)


def principal_may_use_order_tools(roles: tuple[str, ...] | list[str]) -> bool:
    return any(role.casefold() == "user" for role in roles)


def order_tool_user_id_is_consistent(passed_user_id: str | None) -> bool:
    """
    Fail closed when ContextVar user_id and the caller-passed user_id both exist and disagree.
    When context is unset (unit tests / direct calls), the passed id alone is accepted.
    """
    passed = (passed_user_id or "").strip()
    if not passed:
        return False
    context_uid = (get_request_user_id() or "").strip()
    if context_uid and context_uid != passed:
        logger.warning(
            "Order tool identity mismatch | context_user_id=%s | passed_user_id=%s",
            context_uid,
            passed,
        )
        return False
    return True
