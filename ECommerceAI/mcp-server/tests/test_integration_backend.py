"""
Live integration tests against the local ASP.NET Core development backend.

How it works:
  - Checks whether BACKEND_API_BASE_URL (default http://localhost:5006) is running.
  - If the backend is NOT running, every test in this file skips cleanly (so offline/CI unit runs pass).
  - If the backend IS running, spawns the real MCP server over stdio and executes real
    MCP call_tool() requests end-to-end against ASP.NET Core + SQL Server.
"""

# Cell 1: imports
import json
from pathlib import Path
import sys

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import pytest

from app import config

SERVER_ROOT = Path(__file__).resolve().parents[1]


# Cell 2: helper to check if the local development backend is reachable
async def require_live_backend() -> None:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{config.BACKEND_API_BASE_URL}/api/categories")
        if response.status_code != 200:
            pytest.skip(f"Development backend returned HTTP {response.status_code}; skipping live integration test.")
    except httpx.HTTPError:
        pytest.skip(f"Development backend not reachable at {config.BACKEND_API_BASE_URL}; skipping live integration test.")


# Cell 3: end-to-end MCP stdio -> ASP.NET Core -> SQL Server integration test
async def test_live_backend_mcp_tools_end_to_end():
    # Step 1: skip cleanly if the local ASP.NET Core backend is not running
    await require_live_backend()

    # Step 2: spawn the real MCP server over stdio and exercise all three approved tools
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.server"],
        cwd=str(SERVER_ROOT),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            categories_res = await session.call_tool("get_categories", arguments={})
            browse_res = await session.call_tool("search_products", arguments={"page_size": 5})
            empty_res = await session.call_tool(
                "search_products",
                arguments={"search_term": "nonexistent-product-xyz-99999"},
            )
            missing_detail_res = await session.call_tool(
                "get_product_details",
                arguments={"product_id": 999999},
            )

            # Parse results
            categories = json.loads(categories_res.content[0].text)
            browse = json.loads(browse_res.content[0].text)
            empty = json.loads(empty_res.content[0].text)
            missing_detail = json.loads(missing_detail_res.content[0].text)

            # Step 3: verify categories are active-only (no inactive QA records leaked)
            assert "error" not in categories
            assert categories["total_count"] == len(categories["categories"])
            for category in categories["categories"]:
                assert category["is_active"] is True
                assert category["category_id"] >= 1
                assert category["name"]

            # Step 4: verify product browse + live get_product_details for the first real product
            assert "error" not in browse
            if browse["products"]:
                first_product = browse["products"][0]
                assert first_product["is_active"] is True
                detail_res = await session.call_tool(
                    "get_product_details",
                    arguments={"product_id": first_product["product_id"]},
                )
                detail = json.loads(detail_res.content[0].text)
                assert detail["found"] is True
                assert detail["product"]["product_id"] == first_product["product_id"]
                assert detail["product"]["name"] == first_product["name"]

            # Step 5: verify empty search and 404 product details against real backend
            assert empty["products"] == []
            assert empty["total_count"] == 0
            assert missing_detail["found"] is False
            assert missing_detail["product"] is None
