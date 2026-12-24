"""Unit tests for ownership-scoped order tools (Unit 2)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.mcp_client import ALL_APPROVED_TOOLS, execute_approved_tool, select_bound_tools
from app.services.order_tools import (
    APPROVED_ORDER_TOOLS,
    build_order_tools,
    principal_may_use_order_tools,
    validate_order_tool_arguments,
)


def make_fake_tool(name: str):
    from langchain_core.tools import StructuredTool

    async def noop(**kwargs):
        return "{}"

    return StructuredTool.from_function(coroutine=noop, name=name, description=name)


def test_approved_order_tools_are_exact():
    assert APPROVED_ORDER_TOOLS == frozenset({"get_my_orders", "get_my_order_by_id"})
    assert APPROVED_ORDER_TOOLS.issubset(ALL_APPROVED_TOOLS)


def test_principal_may_use_order_tools_user_only():
    assert principal_may_use_order_tools(("User",)) is True
    assert principal_may_use_order_tools(("Admin",)) is False
    assert principal_may_use_order_tools(("Admin", "User")) is True
    assert principal_may_use_order_tools(()) is False


def test_validate_rejects_customer_id_spoofing():
    cleaned, err = validate_order_tool_arguments(
        "get_my_orders",
        {"page": 1, "customer_id": "someone-else"},
    )
    assert cleaned is None
    assert err is not None
    assert "customer_id" in err


def test_validate_rejects_user_id_spoofing():
    cleaned, err = validate_order_tool_arguments(
        "get_my_order_by_id",
        {"order_id": 1, "user_id": "spoof"},
    )
    assert cleaned is None
    assert "user_id" in (err or "")


def test_validate_get_my_orders_bounds():
    cleaned, err = validate_order_tool_arguments("get_my_orders", {"page": 1, "page_size": 10})
    assert err is None
    assert cleaned == {"page": 1, "page_size": 10}

    cleaned, err = validate_order_tool_arguments("get_my_orders", {"page": 1, "page_size": 51})
    assert cleaned is None
    assert "page_size" in (err or "")


def test_validate_get_my_order_by_id_requires_positive_id():
    cleaned, err = validate_order_tool_arguments("get_my_order_by_id", {"order_id": 0})
    assert cleaned is None
    assert err is not None

    cleaned, err = validate_order_tool_arguments("get_my_order_by_id", {"order_id": 42})
    assert err is None
    assert cleaned == {"order_id": 42}


def test_build_order_tools_requires_auth_and_user():
    assert build_order_tools(authorization="", user_id="u1") == []
    assert build_order_tools(authorization="Bearer x", user_id="") == []
    tools = build_order_tools(authorization="Bearer x", user_id="u1")
    assert {tool.name for tool in tools} == set(APPROVED_ORDER_TOOLS)


def test_select_bound_tools_merges_catalog_and_orders():
    mcp = [make_fake_tool("search_products"), make_fake_tool("run_sql")]
    orders = build_order_tools(authorization="Bearer x", user_id="u1")
    selected = select_bound_tools(mcp, orders)
    assert {tool.name for tool in selected} == {
        "search_products",
        "get_my_orders",
        "get_my_order_by_id",
    }


@pytest.mark.asyncio
async def test_execute_approved_order_tool_wraps_tool_data():
    tools = build_order_tools(authorization="Bearer test-token", user_id="user-1")
    tools_by_name = {tool.name: tool for tool in tools}

    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.text = '{"items":[],"totalCount":0}'

    with patch("app.services.order_tools.httpx.AsyncClient") as client_cls:
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = None
        client.get = AsyncMock(return_value=fake_response)
        client_cls.return_value = client

        outcome = await execute_approved_tool("get_my_orders", {"page": 1, "page_size": 10}, tools_by_name)

    assert outcome["ok"] is True
    assert '<tool_data tool="get_my_orders">' in outcome["content"]
    client.get.assert_awaited()
    called_kwargs = client.get.await_args.kwargs
    assert called_kwargs["headers"]["Authorization"] == "Bearer test-token"
    assert called_kwargs["params"]["page"] == 1


@pytest.mark.asyncio
async def test_execute_rejects_customer_id_before_http():
    tools = build_order_tools(authorization="Bearer test-token", user_id="user-1")
    tools_by_name = {tool.name: tool for tool in tools}

    with patch("app.services.order_tools.httpx.AsyncClient") as client_cls:
        outcome = await execute_approved_tool(
            "get_my_orders",
            {"page": 1, "customer_id": "other"},
            tools_by_name,
        )
        client_cls.assert_not_called()

    assert outcome["ok"] is False
    assert "customer_id" in outcome["content"]
