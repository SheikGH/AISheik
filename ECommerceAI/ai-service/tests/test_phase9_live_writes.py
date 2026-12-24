"""
Phase 9 W2–W4 — live cancel/place after HITL (offline; HTTP mocked).
"""

# Cell 1: imports
from unittest.mock import AsyncMock

import pytest

from app import config
from app.auth.request_context import bind_request_auth, reset_request_auth
from app.auth.internal_jwt import AuthenticatedPrincipal
from app.graph.approval import execute_simulated_action_node, prepare_approval_node
from app.services.order_tools import validate_order_tool_arguments


def _principal() -> AuthenticatedPrincipal:
    return AuthenticatedPrincipal(
        subject="user:11111111-1111-1111-1111-111111111111",
        user_id="11111111-1111-1111-1111-111111111111",
        email=None,
        roles=("User",),
        correlation_id="corr-1",
        is_service=False,
    )


# Cell 2: argument validation


def test_cancel_my_order_args_require_order_id():
    cleaned, err = validate_order_tool_arguments("cancel_my_order", {"order_id": 42})
    assert err is None
    assert cleaned == {"order_id": 42}

    cleaned2, err2 = validate_order_tool_arguments("cancel_my_order", {})
    assert cleaned2 is None
    assert err2


def test_place_my_order_args_reject_extras_and_identity():
    cleaned, err = validate_order_tool_arguments("place_my_order", {})
    assert err is None
    assert cleaned == {}

    cleaned2, err2 = validate_order_tool_arguments(
        "place_my_order", {"product_id": 1, "quantity": 2}
    )
    assert cleaned2 is None
    assert err2

    cleaned3, err3 = validate_order_tool_arguments(
        "place_my_order", {"user_id": "spoof"}
    )
    assert cleaned3 is None
    assert err3


# Cell 3: execute branch


async def test_approve_stays_simulated_when_live_writes_off(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", False)
    update = await execute_simulated_action_node(
        {
            "approval": {
                "approval_id": "a1",
                "action_type": "cancel_order",
                "order_id": "42",
                "reviewer_note": "ok",
                "status": "pending",
            }
        }
    )
    assert update["approval"]["status"] == "approved_simulated"
    assert "[SIMULATED]" in update["final_answer"]
    assert "No live store data was changed" in update["final_answer"]


async def test_approve_live_cancel_success(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", True)
    monkeypatch.setattr(
        "app.graph.approval.cancel_my_order",
        AsyncMock(
            return_value={
                "ok": True,
                "error": None,
                "detail": "Order cancelled.",
                "status_code": 200,
                "raw_text": '{"Id":42,"Status":"Cancelled"}',
            }
        ),
    )
    tokens = bind_request_auth("Bearer test-token", _principal())
    try:
        update = await execute_simulated_action_node(
            {
                "approval": {
                    "approval_id": "a1",
                    "action_type": "cancel_order",
                    "order_id": "42",
                    "reviewer_note": "customer confirmed",
                    "status": "pending",
                }
            }
        )
    finally:
        reset_request_auth(tokens)

    assert update["approval"]["status"] == "approved_live"
    assert "cancelled in the live store" in update["final_answer"].lower()
    assert "[SIMULATED]" not in update["final_answer"]


async def test_approve_live_cancel_conflict_is_honest(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", True)
    monkeypatch.setattr(
        "app.graph.approval.cancel_my_order",
        AsyncMock(
            return_value={
                "ok": False,
                "error": "conflict",
                "detail": "Cannot cancel an order with status Shipped.",
                "status_code": 409,
            }
        ),
    )
    tokens = bind_request_auth("Bearer test-token", _principal())
    try:
        update = await execute_simulated_action_node(
            {
                "approval": {
                    "approval_id": "a1",
                    "action_type": "cancel_order",
                    "order_id": "7",
                    "reviewer_note": "ok",
                    "status": "pending",
                }
            }
        )
    finally:
        reset_request_auth(tokens)

    assert update["approval"]["status"] == "failed_live"
    assert "NOT cancelled" in update["final_answer"]
    assert "Shipped" in update["final_answer"]


async def test_approve_live_cancel_missing_order_id_fails_closed(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", True)
    runner = AsyncMock()
    monkeypatch.setattr("app.graph.approval.cancel_my_order", runner)
    tokens = bind_request_auth("Bearer test-token", _principal())
    try:
        update = await execute_simulated_action_node(
            {
                "approval": {
                    "approval_id": "a1",
                    "action_type": "cancel_order",
                    "order_id": "UNKNOWN",
                    "status": "pending",
                }
            }
        )
    finally:
        reset_request_auth(tokens)

    assert update["approval"]["status"] == "failed_live"
    assert "NOT cancelled" in update["final_answer"]
    runner.assert_not_called()


async def test_approve_refund_stays_simulated_even_when_live_on(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", True)
    update = await execute_simulated_action_node(
        {
            "approval": {
                "approval_id": "a1",
                "action_type": "refund_order",
                "order_id": "99",
                "reviewer_note": "ok",
                "status": "pending",
            }
        }
    )
    assert update["approval"]["status"] == "approved_simulated"
    assert "[SIMULATED]" in update["final_answer"]
    assert "cancel_order" in update["final_answer"]


# Cell 4: W4 live place


async def test_prepare_place_summary_mentions_cart_when_live_on(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_APPROVAL_EXPIRY_MINUTES", 30)
    update = prepare_approval_node({"user_question": "Please place my order now"})
    assert update["approval"]["action_type"] == "place_order"
    summary = update["approval"]["summary"]
    assert "PLACE" in summary or "place" in summary.lower()
    assert "cart" in summary.lower()
    assert "SIMULATED" not in summary


async def test_approve_live_place_success(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", True)
    monkeypatch.setattr(
        "app.graph.approval.place_my_order",
        AsyncMock(
            return_value={
                "ok": True,
                "error": None,
                "detail": "Order placed.",
                "status_code": 201,
                "order_id": 88,
                "raw_text": '{"Id":88,"Status":"Pending"}',
            }
        ),
    )
    tokens = bind_request_auth("Bearer test-token", _principal())
    try:
        update = await execute_simulated_action_node(
            {
                "approval": {
                    "approval_id": "a1",
                    "action_type": "place_order",
                    "order_id": "UNKNOWN",
                    "reviewer_note": "customer confirmed",
                    "status": "pending",
                }
            }
        )
    finally:
        reset_request_auth(tokens)

    assert update["approval"]["status"] == "approved_live"
    assert update["approval"]["order_id"] == "88"
    assert "88" in update["final_answer"]
    assert "placed in the live store" in update["final_answer"].lower()
    assert "[SIMULATED]" not in update["final_answer"]


async def test_approve_live_place_empty_cart_is_honest(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", True)
    monkeypatch.setattr(
        "app.graph.approval.place_my_order",
        AsyncMock(
            return_value={
                "ok": False,
                "error": "conflict",
                "detail": "Cart is empty.",
                "status_code": 409,
            }
        ),
    )
    tokens = bind_request_auth("Bearer test-token", _principal())
    try:
        update = await execute_simulated_action_node(
            {
                "approval": {
                    "approval_id": "a1",
                    "action_type": "place_order",
                    "order_id": "UNKNOWN",
                    "reviewer_note": "ok",
                    "status": "pending",
                }
            }
        )
    finally:
        reset_request_auth(tokens)

    assert update["approval"]["status"] == "failed_live"
    assert "NOT placed" in update["final_answer"]
    assert "Cart is empty" in update["final_answer"]


async def test_approve_live_place_missing_auth_fails_closed(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", True)
    runner = AsyncMock()
    monkeypatch.setattr("app.graph.approval.place_my_order", runner)
    update = await execute_simulated_action_node(
        {
            "approval": {
                "approval_id": "a1",
                "action_type": "place_order",
                "order_id": "UNKNOWN",
                "status": "pending",
            }
        }
    )
    assert update["approval"]["status"] == "failed_live"
    assert "NOT placed" in update["final_answer"]
    runner.assert_not_called()


async def test_approve_place_stays_simulated_when_live_writes_off(monkeypatch):
    monkeypatch.setattr(config, "AGENT_LIVE_WRITES_ENABLED", False)
    update = await execute_simulated_action_node(
        {
            "approval": {
                "approval_id": "a1",
                "action_type": "place_order",
                "order_id": "UNKNOWN",
                "reviewer_note": "ok",
                "status": "pending",
            }
        }
    )
    assert update["approval"]["status"] == "approved_simulated"
    assert "[SIMULATED]" in update["final_answer"]
