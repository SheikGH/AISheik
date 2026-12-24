"""
Unit 3 offline security matrix for ownership-scoped order tools.

Cross-user isolation is enforced by ASP.NET (subject-bound). These tests lock the
ai-service side: each tool call forwards that caller's Authorization only, never
another user's id from tool args, and Admin-only principals get no order tools.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.auth.internal_jwt import AuthenticatedPrincipal
from app.auth.request_context import (
    bind_request_auth,
    get_request_authorization,
    get_request_correlation_id,
    get_request_roles,
    get_request_user_id,
    reset_request_auth,
)
from app.graph.mcp_subgraph import ask_mcp_via_graph
from app.services.mcp_client import execute_approved_tool
from app.services.order_tools import (
    build_order_tools,
    order_tool_user_id_is_consistent,
    principal_may_use_order_tools,
    validate_order_tool_arguments,
)


USER_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
USER_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


def _mock_client(response: MagicMock):
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.__aexit__.return_value = None
    client.get = AsyncMock(return_value=response)
    return client


@pytest.mark.asyncio
async def test_order_tool_forwards_caller_authorization_only():
    tools_a = build_order_tools(authorization=f"Bearer token-a-{USER_A}", user_id=USER_A)
    tools_by_name = {tool.name: tool for tool in tools_a}

    response = MagicMock(status_code=200, text='{"items":[{"id":1}],"totalCount":1}')
    with patch("app.services.order_tools.httpx.AsyncClient") as client_cls:
        client_cls.return_value = _mock_client(response)
        outcome = await execute_approved_tool("get_my_orders", {"page": 1}, tools_by_name)

    assert outcome["ok"] is True
    headers = client_cls.return_value.get.await_args.kwargs["headers"]
    assert headers["Authorization"] == f"Bearer token-a-{USER_A}"
    assert USER_B not in headers["Authorization"]


@pytest.mark.asyncio
async def test_cross_user_order_id_lookup_surfaces_not_found():
    """User B tool instance calling A's order id must not succeed when backend returns 404."""
    tools_b = build_order_tools(authorization=f"Bearer token-b-{USER_B}", user_id=USER_B)
    tools_by_name = {tool.name: tool for tool in tools_b}

    response = MagicMock(
        status_code=404,
        text='{"title":"Resource not found","detail":"Order 99 was not found."}',
    )
    with patch("app.services.order_tools.httpx.AsyncClient") as client_cls:
        client_cls.return_value = _mock_client(response)
        outcome = await execute_approved_tool(
            "get_my_order_by_id",
            {"order_id": 99},
            tools_by_name,
        )

    assert outcome["ok"] is True  # tool ran; payload reports not_found for the model
    assert "not_found" in outcome["raw_text"]
    headers = client_cls.return_value.get.await_args.kwargs["headers"]
    assert headers["Authorization"] == f"Bearer token-b-{USER_B}"
    path = client_cls.return_value.get.await_args.args[0]
    assert path.endswith("/api/ai-internal/orders/99")


@pytest.mark.asyncio
async def test_spoofed_customer_id_never_reaches_backend():
    tools = build_order_tools(authorization=f"Bearer token-a-{USER_A}", user_id=USER_A)
    tools_by_name = {tool.name: tool for tool in tools}

    with patch("app.services.order_tools.httpx.AsyncClient") as client_cls:
        outcome = await execute_approved_tool(
            "get_my_orders",
            {"page": 1, "customer_id": USER_B},
            tools_by_name,
        )
        client_cls.assert_not_called()

    assert outcome["ok"] is False
    assert "customer_id" in outcome["content"]


def test_admin_only_principal_cannot_use_order_tools():
    assert principal_may_use_order_tools(("Admin",)) is False
    assert build_order_tools(authorization="Bearer admin", user_id=USER_A)  # tools exist if forced
    # Registration gate used by ask_mcp_via_graph:
    assert principal_may_use_order_tools(("Admin",)) is False


def test_request_context_isolates_authorization_per_bind():
    principal_a = AuthenticatedPrincipal(
        subject=USER_A,
        user_id=USER_A,
        email="a@example.com",
        roles=("User",),
        correlation_id="c1",
        is_service=False,
    )
    principal_b = AuthenticatedPrincipal(
        subject=USER_B,
        user_id=USER_B,
        email="b@example.com",
        roles=("User",),
        correlation_id="c2",
        is_service=False,
    )

    tokens_a = bind_request_auth(f"Bearer a-{USER_A}", principal_a)
    try:
        assert get_request_authorization() == f"Bearer a-{USER_A}"
        assert get_request_user_id() == USER_A
        assert get_request_roles() == ("User",)
        assert get_request_correlation_id() == "c1"
    finally:
        reset_request_auth(tokens_a)

    tokens_b = bind_request_auth(f"Bearer b-{USER_B}", principal_b)
    try:
        assert get_request_authorization() == f"Bearer b-{USER_B}"
        assert get_request_user_id() == USER_B
        assert get_request_correlation_id() == "c2"
    finally:
        reset_request_auth(tokens_b)

    assert get_request_authorization() is None
    assert get_request_user_id() is None
    assert get_request_correlation_id() is None


@pytest.mark.asyncio
async def test_ask_mcp_via_graph_skips_order_tools_for_admin(monkeypatch):
    captured = {}

    async def fake_run_with_mcp_tools(action):
        return await action([])

    async def fake_run_subgraph(model, tools, history, question, **kwargs):
        captured["order_tools"] = kwargs.get("order_tools") or []
        return {"answer": "ok", "tools_used": [], "mcp_results": []}

    monkeypatch.setattr("app.graph.mcp_subgraph.run_with_mcp_tools", fake_run_with_mcp_tools)
    monkeypatch.setattr("app.graph.mcp_subgraph.create_mcp_chat_model", lambda: object())
    monkeypatch.setattr("app.graph.mcp_subgraph.run_mcp_tool_subgraph", fake_run_subgraph)

    await ask_mcp_via_graph(
        [],
        "What are my orders?",
        authorization="Bearer admin-token",
        user_id=USER_A,
        roles=("Admin",),
    )
    assert captured["order_tools"] == []


@pytest.mark.asyncio
async def test_ask_mcp_via_graph_binds_order_tools_for_user(monkeypatch):
    captured = {}

    async def fake_run_with_mcp_tools(action):
        return await action([])

    async def fake_run_subgraph(model, tools, history, question, **kwargs):
        captured["order_tools"] = [tool.name for tool in (kwargs.get("order_tools") or [])]
        return {"answer": "ok", "tools_used": [], "mcp_results": []}

    monkeypatch.setattr("app.graph.mcp_subgraph.run_with_mcp_tools", fake_run_with_mcp_tools)
    monkeypatch.setattr("app.graph.mcp_subgraph.create_mcp_chat_model", lambda: object())
    monkeypatch.setattr("app.graph.mcp_subgraph.run_mcp_tool_subgraph", fake_run_subgraph)

    await ask_mcp_via_graph(
        [],
        "What are my orders?",
        authorization="Bearer user-token",
        user_id=USER_A,
        roles=("User",),
    )
    assert set(captured["order_tools"]) == {"get_my_orders", "get_my_order_by_id"}


@pytest.mark.asyncio
async def test_ask_mcp_via_graph_skips_order_tools_on_identity_mismatch(monkeypatch):
    captured = {}

    async def fake_run_with_mcp_tools(action):
        return await action([])

    async def fake_run_subgraph(model, tools, history, question, **kwargs):
        captured["order_tools"] = kwargs.get("order_tools") or []
        return {"answer": "ok", "tools_used": [], "mcp_results": []}

    monkeypatch.setattr("app.graph.mcp_subgraph.run_with_mcp_tools", fake_run_with_mcp_tools)
    monkeypatch.setattr("app.graph.mcp_subgraph.create_mcp_chat_model", lambda: object())
    monkeypatch.setattr("app.graph.mcp_subgraph.run_mcp_tool_subgraph", fake_run_subgraph)

    principal = AuthenticatedPrincipal(
        subject=USER_A,
        user_id=USER_A,
        email=None,
        roles=("User",),
        correlation_id="corr-1",
        is_service=False,
    )
    tokens = bind_request_auth(f"Bearer token-{USER_A}", principal)
    try:
        await ask_mcp_via_graph(
            [],
            "What are my orders?",
            authorization=f"Bearer token-{USER_A}",
            user_id=USER_B,
            roles=("User",),
        )
    finally:
        reset_request_auth(tokens)

    assert captured["order_tools"] == []


def test_order_tool_user_id_is_consistent_fail_closed():
    principal = AuthenticatedPrincipal(
        subject=USER_A,
        user_id=USER_A,
        email=None,
        roles=("User",),
        correlation_id="c",
        is_service=False,
    )
    tokens = bind_request_auth("Bearer x", principal)
    try:
        assert order_tool_user_id_is_consistent(USER_A) is True
        assert order_tool_user_id_is_consistent(USER_B) is False
    finally:
        reset_request_auth(tokens)


def test_validate_order_tool_arguments_rejects_unexpected_keys():
    cleaned, err = validate_order_tool_arguments(
        "get_my_orders",
        {"page": 1, "page_size": 10, "sort": "desc"},
    )
    assert cleaned is None
    assert err is not None
    assert "Unexpected argument" in err


@pytest.mark.asyncio
async def test_order_tool_forwards_correlation_id_header():
    principal = AuthenticatedPrincipal(
        subject=USER_A,
        user_id=USER_A,
        email=None,
        roles=("User",),
        correlation_id="corr-order-1",
        is_service=False,
    )
    tokens = bind_request_auth(f"Bearer token-{USER_A}", principal)
    tools = build_order_tools(authorization=f"Bearer token-{USER_A}", user_id=USER_A)
    tools_by_name = {tool.name: tool for tool in tools}
    response = MagicMock(status_code=200, text='{"items":[],"totalCount":0}')
    try:
        with patch("app.services.order_tools.httpx.AsyncClient") as client_cls:
            client_cls.return_value = _mock_client(response)
            outcome = await execute_approved_tool("get_my_orders", {"page": 1}, tools_by_name)
    finally:
        reset_request_auth(tokens)

    assert outcome["ok"] is True
    headers = client_cls.return_value.get.await_args.kwargs["headers"]
    assert headers["X-Correlation-ID"] == "corr-order-1"
