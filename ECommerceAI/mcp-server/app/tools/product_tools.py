"""
Read-only MCP tools for live E-Commerce products.

Tools exposed here (strictly read-only):
  1) search_products      -> search or browse active products with pagination
  2) get_product_details  -> retrieve full details of one product by ID

Every product field comes directly from the ASP.NET Core ProductDto.
Availability (in_stock) is derived strictly from isActive and stockQuantity > 0.
"""

# Cell 1: imports and logger
import logging
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, ValidationError

from app import config
from app.services.backend_client import (
    BackendProductDto,
    fetch_product_by_id,
    fetch_products,
)
from app.services.exceptions import BackendApiError, BackendNotFoundError
from app.tools.common import build_error_response, map_backend_error, truncate_text

logger = logging.getLogger(__name__)

MAX_SEARCH_TERM_LENGTH = 200


# Cell 2: Pydantic input validation models
class SearchProductsInput(BaseModel):
    search_term: str = Field(default="", max_length=MAX_SEARCH_TERM_LENGTH)
    category_id: int | None = Field(default=None, ge=1)
    page_number: int = Field(default=1, ge=1)
    page_size: int = Field(default=10, ge=1)


class GetProductDetailsInput(BaseModel):
    product_id: int = Field(ge=1)


# Cell 3: DTO-to-tool-output formatters (never fabricate fields)
def format_product_summary(product: BackendProductDto) -> dict:
    # Step 1: availability is supported by the backend via isActive + stockQuantity
    in_stock = bool(product.is_active and product.stock_quantity > 0)

    # Step 2: return only verified backend fields plus derived in_stock flag
    return {
        "product_id": product.id,
        "name": product.name,
        "description": truncate_text(product.description),
        "price": product.price,
        "category_id": product.category_id,
        "category_name": product.category_name,
        "stock_quantity": product.stock_quantity,
        "is_active": product.is_active,
        "in_stock": in_stock,
    }


def format_product_details(product: BackendProductDto) -> dict:
    # Step 1: start with the summary fields
    details = format_product_summary(product)

    # Step 2: add the remaining verified ProductDto fields for detail views
    details["image_url"] = product.image_url
    details["created_date"] = product.created_date
    details["updated_date"] = product.updated_date
    return details


# Cell 4: validate search_products parameters (rejects booleans, bad ranges, oversized terms)
def validate_search_inputs(
    search_term: str,
    category_id: int | None,
    page_number: int,
    page_size: int | None,
) -> tuple[SearchProductsInput | None, dict | None]:
    # Step 1: use configured default page_size when omitted
    effective_page_size = config.DEFAULT_PAGE_SIZE if page_size is None else page_size

    # Step 2: reject booleans passed where integers are expected (in Python, isinstance(True, int) is True)
    if (
        isinstance(category_id, bool)
        or isinstance(page_number, bool)
        or isinstance(effective_page_size, bool)
    ):
        return None, build_error_response(
            "validation_error",
            "category_id, page_number, and page_size must be positive integers.",
        )

    # Step 3: trim search_term and validate all fields with Pydantic
    if not isinstance(search_term, str):
        return None, build_error_response("validation_error", "search_term must be a string.")

    try:
        validated = SearchProductsInput(
            search_term=search_term.strip(),
            category_id=category_id,
            page_number=page_number,
            page_size=effective_page_size,
        )
    except ValidationError:
        return None, build_error_response(
            "validation_error",
            (
                f"Invalid search parameters. search_term must be at most {MAX_SEARCH_TERM_LENGTH} "
                f"characters, category_id (if set) must be >= 1, page_number must be >= 1, "
                f"and page_size must be between 1 and {config.MAX_PAGE_SIZE}."
            ),
        )

    # Step 4: enforce the configured maximum page size limit (protects LLM context)
    if validated.page_size > config.MAX_PAGE_SIZE:
        return None, build_error_response(
            "validation_error",
            f"page_size cannot exceed {config.MAX_PAGE_SIZE}.",
        )

    return validated, None


# Cell 5: Tool 1 — search_products
# Example output: {"products": [{"product_id": 1, "name": "Laptop", ...}], "total_count": 1, ...}
async def search_products(
    search_term: Annotated[
        str,
        Field(
            description=(
                "Keyword to match against product name or description (max 200 characters). "
                "Leave empty to browse active products, optionally filtered by category_id."
            )
        ),
    ] = "",
    category_id: Annotated[
        int | None,
        Field(description="Optional positive integer category ID to filter products by category."),
    ] = None,
    page_number: Annotated[
        int,
        Field(description="1-based page number to retrieve (default 1, must be >= 1)."),
    ] = 1,
    page_size: Annotated[
        int | None,
        Field(description="Number of products per page (default 10, between 1 and 20)."),
    ] = None,
) -> dict:
    # Step 1: validate all tool inputs before calling the backend API
    validated, error = validate_search_inputs(search_term, category_id, page_number, page_size)
    if error is not None or validated is None:
        logger.warning("search_products validation failed")
        return error or build_error_response("validation_error", "Invalid search parameters.")

    # Step 2: query the ASP.NET Core backend API for active products only
    try:
        page = await fetch_products(
            search_term=validated.search_term,
            category_id=validated.category_id,
            page_number=validated.page_number,
            page_size=validated.page_size,
            is_active=True,
        )
    except BackendApiError as api_error:
        return map_backend_error(api_error)

    # Step 3: convert backend DTOs into the clean tool output shape
    products = [format_product_summary(item) for item in page.items]
    message = (
        f"Found {page.total_count} product(s)."
        if page.total_count > 0
        else "No matching products were found."
    )

    return {
        "products": products,
        "page_number": page.page,
        "page_size": page.page_size,
        "total_count": page.total_count,
        "total_pages": page.total_pages,
        "message": message,
    }


# Cell 6: Tool 2 — get_product_details
# Example output: {"found": True, "product": {"product_id": 1, "name": "Laptop", ...}, ...}
async def get_product_details(
    product_id: Annotated[
        int,
        Field(description="Positive integer ID of the product to look up (for example, 1)."),
    ],
) -> dict:
    # Step 1: validate product_id (reject booleans and values < 1)
    if isinstance(product_id, bool):
        return build_error_response("validation_error", "product_id must be a positive integer.")

    try:
        validated = GetProductDetailsInput(product_id=product_id)
    except ValidationError:
        logger.warning("get_product_details validation failed for product_id=%r", product_id)
        return build_error_response(
            "validation_error",
            "product_id must be a positive integer (>= 1).",
        )

    # Step 2: request the product from GET /api/products/{product_id}
    try:
        product = await fetch_product_by_id(validated.product_id)
    except BackendNotFoundError:
        return {
            "found": False,
            "product": None,
            "message": f"Product {validated.product_id} was not found.",
        }
    except BackendApiError as api_error:
        return map_backend_error(api_error)

    # Step 3: return verified product details
    return {
        "found": True,
        "product": format_product_details(product),
        "message": "Product details retrieved.",
    }


# Cell 7: register product tools on the FastMCP server
def register_product_tools(server: FastMCP) -> None:
    # Step 1: register search_products
    server.add_tool(
        search_products,
        name="search_products",
        description=(
            "Search or browse live active products in the E-Commerce store catalog. "
            "Returns product ID, name, description, price, category, stock quantity, and availability."
        ),
    )

    # Step 2: register get_product_details
    server.add_tool(
        get_product_details,
        name="get_product_details",
        description=(
            "Retrieve full live details for a single product by its numeric product_id, "
            "including price, stock quantity, availability, category, and timestamps."
        ),
    )
