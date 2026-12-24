"""
Read-only MCP tool for live E-Commerce product categories.

Tool exposed here (strictly read-only):
  - get_categories -> retrieve active product categories from GET /api/categories?isActive=true

Every category field comes directly from the ASP.NET Core CategoryDto.
"""

# Cell 1: imports
from mcp.server.fastmcp import FastMCP

from app.services.backend_client import BackendCategoryDto, fetch_categories
from app.services.exceptions import BackendApiError
from app.tools.common import map_backend_error, truncate_text


# Cell 2: DTO-to-tool-output formatter (never fabricate fields)
def format_category(category: BackendCategoryDto) -> dict:
    # Step 1: return only verified backend CategoryDto fields
    return {
        "category_id": category.id,
        "name": category.name,
        "description": truncate_text(category.description),
        "is_active": category.is_active,
    }


# Cell 3: Tool 3 — get_categories
# Example output: {"categories": [{"category_id": 1, "name": "Electronics", ...}], "total_count": 3, ...}
async def get_categories() -> dict:
    # Step 1: fetch active categories from the ASP.NET Core backend API
    try:
        items = await fetch_categories(is_active=True)
    except BackendApiError as api_error:
        return map_backend_error(api_error)

    # Step 2: convert backend DTOs into the clean tool output shape
    categories = [format_category(item) for item in items]
    message = (
        f"Found {len(categories)} active category(ies)."
        if categories
        else "No active categories were found."
    )

    return {
        "categories": categories,
        "total_count": len(categories),
        "message": message,
    }


# Cell 4: register category tool on the FastMCP server
def register_category_tools(server: FastMCP) -> None:
    # Step 1: register get_categories
    server.add_tool(
        get_categories,
        name="get_categories",
        description=(
            "Retrieve the list of active product categories currently available in the store, "
            "including each category's ID, name, and description."
        ),
    )
