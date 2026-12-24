"""
Phase 6 security matrix checks (Python AI service).

These tests lock the acceptance criteria that belong on the AI service side.
ASP.NET / Angular coverage lives in their own test projects.
"""

from unittest.mock import AsyncMock

from app.auth.internal_jwt import AuthenticatedPrincipal
from app.models.schemas import ChatRequest
from app.services.chat_service import build_owned_thread_id, run_chat
from app.services.mcp_client import ALL_APPROVED_TOOLS, APPROVED_MCP_TOOLS, filter_approved_tools
from app.services.order_tools import APPROVED_ORDER_TOOLS
from tests.auth_helpers import auth_header_admin, auth_header_user, mint_internal_token


def make_fake_tool(name: str):
    from langchain_core.tools import StructuredTool

    async def noop(**kwargs):
        return "{}"

    return StructuredTool.from_function(coroutine=noop, name=name, description=name)


def test_approved_mcp_tools_are_exactly_the_read_only_catalog():
    assert APPROVED_MCP_TOOLS == frozenset(
        {"search_products", "get_product_details", "get_categories"}
    )
    assert APPROVED_ORDER_TOOLS == frozenset({"get_my_orders", "get_my_order_by_id"})
    assert ALL_APPROVED_TOOLS == APPROVED_MCP_TOOLS | APPROVED_ORDER_TOOLS
    assert APPROVED_ORDER_TOOLS.isdisjoint(APPROVED_MCP_TOOLS)


def test_unapproved_mcp_tools_are_filtered_out():
    tools = [
        make_fake_tool("search_products"),
        make_fake_tool("run_sql"),
        make_fake_tool("refund_order"),
    ]
    approved = filter_approved_tools(tools)
    assert {tool.name for tool in approved} == {"search_products"}


def test_owned_thread_id_binds_user_and_conversation():
    assert build_owned_thread_id("user-a", "c1") == "user-a:c1"
    assert build_owned_thread_id("user-b", "c1") == "user-b:c1"
    assert build_owned_thread_id("user-a", "c1") != build_owned_thread_id("user-b", "c1")


async def test_verified_user_id_reaches_langgraph(monkeypatch):
    captured = {}

    async def fake_graph(**kwargs):
        captured.update(kwargs)
        return {"final_answer": "OK", "route": "general", "rag_sources": []}

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", fake_graph)
    monkeypatch.setattr("app.services.chat_service.is_tracing_enabled", lambda: False)

    principal = AuthenticatedPrincipal(
        subject="11111111-1111-1111-1111-111111111111",
        user_id="11111111-1111-1111-1111-111111111111",
        email=None,
        roles=("User",),
        correlation_id="c",
        is_service=False,
    )
    await run_chat(ChatRequest(message="Hi", conversation_id="conv-9"), principal=principal)

    assert captured["user_id"] == "11111111-1111-1111-1111-111111111111"
    assert captured["thread_id"] == "11111111-1111-1111-1111-111111111111:conv-9"
    assert captured["conversation_id"] == "conv-9"


def test_admin_role_required_for_ingest(admin_client, client, monkeypatch):
    monkeypatch.setattr(
        "app.api.knowledge_routes.ingest_faq_documents",
        AsyncMock(
            return_value={
                "added": [],
                "updated": [],
                "unchanged": [],
                "errors": [],
                "duplicates": [],
                "stale": [],
            }
        ),
    )
    assert admin_client.post("/api/knowledge/ingest").status_code == 200
    assert client.post("/api/knowledge/ingest").status_code == 403


def test_browser_access_token_style_jwt_without_token_use_is_rejected(anonymous_client):
    # A JWT signed with the internal key but missing token_use=ai_internal must fail
    token = mint_internal_token(
        subject="11111111-1111-1111-1111-111111111111",
        roles=["User"],
        token_use="access",
    )
    response = anonymous_client.post(
        "/api/ai/chat",
        json={"message": "Hi"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


def test_user_header_helpers_cover_user_and_admin():
    assert "Authorization" in auth_header_user()
    assert "Authorization" in auth_header_admin()
