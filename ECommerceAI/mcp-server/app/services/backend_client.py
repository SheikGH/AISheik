"""
Async HTTPX client for the existing ASP.NET Core E-Commerce API.

What this file does:
  1) Defines Pydantic models matching the real C# DTOs (ProductDto, CategoryDto, PagedResult)
  2) Sends read-only HTTP GET requests with a configurable base URL and timeout
  3) Validates every JSON response against those DTO models
  4) Turns network errors and HTTP status codes into clear, safe exception types

Security rule:
  - Read-only GET endpoints only (no POST, PUT, DELETE).
  - Never connects directly to SQL Server.
  - Never calls authenticated customer/admin endpoints (/api/cart, /api/orders, /api/auth).
"""

# Cell 1: imports and logger
import logging
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app import config
from app.services.exceptions import (
    BackendApiError,
    BackendNotFoundError,
    BackendResponseError,
    BackendTimeoutError,
    BackendUnavailableError,
    BackendValidationError,
)

logger = logging.getLogger(__name__)


# Cell 2: Pydantic models matching the verified ASP.NET Core DTOs (camelCase JSON)
class BackendProductDto(BaseModel):
    """Matches ECommerce.Application.DTOs.ProductDto."""

    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str
    description: str | None = None
    price: float
    stock_quantity: int = Field(alias="stockQuantity")
    category_id: int = Field(alias="categoryId")
    category_name: str | None = Field(default=None, alias="categoryName")
    image_url: str | None = Field(default=None, alias="imageUrl")
    created_date: str = Field(alias="createdDate")
    updated_date: str | None = Field(default=None, alias="updatedDate")
    is_active: bool = Field(alias="isActive")


class BackendPagedProductsDto(BaseModel):
    """Matches ECommerce.Application.Common.PagedResult<ProductDto>."""

    model_config = ConfigDict(populate_by_name=True)

    items: list[BackendProductDto]
    page: int
    page_size: int = Field(alias="pageSize")
    total_count: int = Field(alias="totalCount")
    total_pages: int = Field(alias="totalPages")


class BackendCategoryDto(BaseModel):
    """Matches ECommerce.Application.DTOs.CategoryDto."""

    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str
    description: str | None = None
    is_active: bool = Field(alias="isActive")
    created_date: str = Field(alias="createdDate")


# Cell 3: low-level read-only GET helper with timeout, logging, and error mapping
async def _get_json(path: str, params: dict[str, Any] | None = None) -> Any:
    # Step 1: build the full backend URL (e.g. http://localhost:5006/api/products)
    url = config.BACKEND_API_BASE_URL.rstrip("/") + path
    logger.info("Backend GET %s | params=%s", path, params)

    # Step 2: send the async HTTP GET request with the configured timeout
    try:
        async with httpx.AsyncClient(timeout=config.BACKEND_API_TIMEOUT_SECONDS) as client:
            response = await client.get(url, params=params)
    except httpx.TimeoutException as error:
        logger.warning("Backend request timed out: GET %s", path)
        raise BackendTimeoutError("The store catalog service timed out.") from error
    except httpx.HTTPError as error:
        logger.warning("Backend connection failed: GET %s (%s)", path, type(error).__name__)
        raise BackendUnavailableError("Could not connect to the store catalog service.") from error

    # Step 3: map non-2xx HTTP status codes to clear error types
    if response.status_code == 404:
        logger.info("Backend returned 404 for GET %s", path)
        raise BackendNotFoundError("The requested resource was not found.")
    if response.status_code == 400:
        logger.warning("Backend rejected parameters (400) for GET %s", path)
        raise BackendValidationError("The store catalog rejected the search parameters.")
    if response.status_code >= 400:
        logger.error("Backend returned HTTP %s for GET %s", response.status_code, path)
        raise BackendApiError(f"Store catalog API returned HTTP {response.status_code}.")

    # Step 4: parse the JSON body
    try:
        return response.json()
    except ValueError as error:
        logger.error("Backend returned invalid JSON for GET %s", path)
        raise BackendResponseError("Store catalog returned invalid JSON.") from error


# Cell 4: fetch products (uses /api/products/search when a term is given, /api/products otherwise)
# Example output: BackendPagedProductsDto(items=[BackendProductDto(id=1, name='Laptop', ...)], page=1, ...)
async def fetch_products(
    search_term: str = "",
    category_id: int | None = None,
    page_number: int = 1,
    page_size: int = 10,
    is_active: bool | None = True,
) -> BackendPagedProductsDto:
    # Step 1: clean the search term and build backend query parameters (camelCase)
    cleaned_term = search_term.strip()
    params: dict[str, Any] = {
        "page": page_number,
        "pageSize": page_size,
    }
    if category_id is not None:
        params["categoryId"] = category_id
    if is_active is not None:
        params["isActive"] = str(is_active).lower()

    # Step 2: choose the matching verified backend endpoint
    # Why: GET /api/products/search requires a non-empty search term;
    #      GET /api/products allows listing/filtering active products without a keyword.
    if cleaned_term:
        params["search"] = cleaned_term
        path = "/api/products/search"
    else:
        path = "/api/products"

    # Step 3: call the backend API and validate the paged DTO response
    data = await _get_json(path, params=params)
    try:
        return BackendPagedProductsDto.model_validate(data)
    except ValidationError as error:
        logger.error("Unexpected product list payload from backend: %s", error)
        raise BackendResponseError("Store catalog returned an unexpected product list format.") from error


# Cell 5: fetch one product by ID (GET /api/products/{id})
# Example output: BackendProductDto(id=1, name='Laptop', price=2500.0, stock_quantity=7, ...)
async def fetch_product_by_id(product_id: int) -> BackendProductDto:
    # Step 1: call GET /api/products/{product_id}
    data = await _get_json(f"/api/products/{product_id}")

    # Step 2: validate the response against ProductDto
    try:
        return BackendProductDto.model_validate(data)
    except ValidationError as error:
        logger.error("Unexpected product payload from backend: %s", error)
        raise BackendResponseError("Store catalog returned an unexpected product format.") from error


# Cell 6: fetch product categories (GET /api/categories)
# Example output: [BackendCategoryDto(id=1, name='Electronics', ...), ...]
async def fetch_categories(is_active: bool | None = True) -> list[BackendCategoryDto]:
    # Step 1: optionally filter to active categories (hides inactive QA/retired records)
    params: dict[str, Any] | None = None
    if is_active is not None:
        params = {"isActive": str(is_active).lower()}

    # Step 2: call GET /api/categories (returns a JSON array, not a paged object)
    data = await _get_json("/api/categories", params=params)
    if not isinstance(data, list):
        logger.error("Expected a JSON list from GET /api/categories, got %s", type(data).__name__)
        raise BackendResponseError("Store catalog returned an unexpected category list format.")

    # Step 3: validate each category item against CategoryDto
    try:
        return [BackendCategoryDto.model_validate(item) for item in data]
    except ValidationError as error:
        logger.error("Unexpected category item from backend: %s", error)
        raise BackendResponseError("Store catalog returned an unexpected category format.") from error
