"""
Startup, tool discovery, and MCP stdio protocol tests for app/server.py.

Verifies:
  1) FastMCP server instance builds cleanly with configured name
  2) Real MCP server subprocess starts over stdio and completes initialize() + list_tools()
  3) Discovered tool schemas expose the exact 3 approved read-only tools with descriptions
  4) Real MCP call_tool() over stdio returns structured validation and backend-unavailable errors
     (no running ASP.NET Core backend required)
"""

# Cell 1: imports
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import pytest

from app import config
from app.server import create_mcp_server, run_server

SERVER_ROOT = Path(__file__).resolve().parents[1]


# Cell 2: FastMCP construction and transport validation tests
def test_create_mcp_server_uses_configured_name():
    # Step 1: build the server instance
    server = create_mcp_server()

    # Step 2 & 3: verify its name matches config.MCP_SERVER_NAME
    assert server.name == config.MCP_SERVER_NAME


def test_run_server_rejects_unsupported_transport(monkeypatch):
    # Step 1: set an unsupported transport name
    monkeypatch.setattr(config, "MCP_TRANSPORT", "unknown-transport")

    # Step 2 & 3: verify a clear ValueError is raised
    with pytest.raises(ValueError, match="Unsupported MCP_TRANSPORT"):
        run_server()


# Cell 3: real MCP stdio startup, tool discovery, and schema inspection test
async def test_mcp_server_starts_over_stdio_and_discovers_approved_tools():
    # Step 1: describe how to launch `python -m app.server` over stdio
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.server"],
        cwd=str(SERVER_ROOT),
    )

    # Step 2: spawn the MCP server subprocess and complete handshake + tool discovery
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_result = await session.initialize()
            tools_result = await session.list_tools()

    # Step 3: verify server identity and exact read-only tool allowlist
    assert init_result.serverInfo.name == config.MCP_SERVER_NAME
    tools_by_name = {tool.name: tool for tool in tools_result.tools}
    assert set(tools_by_name.keys()) == {
        "search_products",
        "get_product_details",
        "get_categories",
    }

    # Step 4: verify every tool has a clear description and expected parameter schema
    for tool in tools_by_name.values():
        assert tool.description and len(tool.description) > 10

    search_props = tools_by_name["search_products"].inputSchema["properties"]
    assert set(search_props.keys()) == {"search_term", "category_id", "page_number", "page_size"}
    for prop in search_props.values():
        assert prop.get("description")

    detail_schema = tools_by_name["get_product_details"].inputSchema
    assert detail_schema["required"] == ["product_id"]
    assert detail_schema["properties"]["product_id"].get("description")

    assert tools_by_name["get_categories"].inputSchema["properties"] == {}


# Cell 4: real MCP stdio call_tool() tests (validation + unreachable backend)
async def test_mcp_stdio_call_tool_validation_and_unavailable_backend():
    # Step 1: launch MCP server pointing to an unused local port so the backend is guaranteed offline
    # Why 5s timeout: Windows loopback takes ~2s to return WSAECONNREFUSED, so 5s avoids timing out first
    env = {
        **os.environ,
        "BACKEND_API_BASE_URL": "http://127.0.0.1:59999",
        "BACKEND_API_TIMEOUT_SECONDS": "5",
    }
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.server"],
        cwd=str(SERVER_ROOT),
        env=env,
    )

    # Step 2: call tools over real MCP JSON-RPC stdio
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            invalid_result = await session.call_tool(
                "search_products",
                arguments={"page_size": 99},
            )
            offline_result = await session.call_tool(
                "get_categories",
                arguments={},
            )

    # Step 3: decode JSON payloads returned over MCP and verify structured errors
    assert invalid_result.isError is False
    invalid_payload = json.loads(invalid_result.content[0].text)
    assert invalid_payload["error"] is True
    assert invalid_payload["error_type"] == "validation_error"

    assert offline_result.isError is False
    offline_payload = json.loads(offline_result.content[0].text)
    assert offline_payload["error"] is True
    assert offline_payload["error_type"] == "backend_unavailable"
