"""
Approved read-only MCP catalog tools.

Tools registered on the MCP server:
  - search_products      (app/tools/product_tools.py)
  - get_product_details  (app/tools/product_tools.py)
  - get_categories       (app/tools/category_tools.py)
"""

from app.tools.category_tools import get_categories, register_category_tools
from app.tools.product_tools import (
    get_product_details,
    register_product_tools,
    search_products,
)

__all__ = [
    "get_categories",
    "get_product_details",
    "register_category_tools",
    "register_product_tools",
    "search_products",
]
