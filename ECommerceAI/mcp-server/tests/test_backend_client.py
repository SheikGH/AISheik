"""
Unit tests for app/services/backend_client.py.

Every test mocks the ASP.NET Core backend over httpx.MockTransport
to verify endpoint URLs, camelCase query parameters, DTO validation, and error handling.
"""

# Cell 1: imports and sample DTO payloads matching real ASP.NET Core JSON
import httpx
import pytest

from app.services.backend_client import (
    fetch_categories,
    fetch_product_by_id,
    fetch_products,
)
from app.services.exceptions import (
    BackendApiError,
    BackendNotFoundError,
    BackendResponseError,
    BackendTimeoutError,
    BackendUnavailableError,
    BackendValidationError,
)

SAMPLE_PRODUCT_JSON = {
    "id": 1,
    "name": "Laptop",
    "description": "14-inch laptop for work and study",
    "price": 2500.0,
    "stockQuantity": 7,
    "categoryId": 1,
    "categoryName": "Electronics",
    "imageUrl": "https://example.com/laptop.jpg",
    "createdDate": "2026-01-01T00:00:00",
    "updatedDate": "2026-11-21T20:43:30.1945914",
    "isActive": True,
}

SAMPLE_CATEGORY_JSON = {
    "id": 1,
    "name": "Electronics",
    "description": "Devices and accessories",
    "isActive": True,
    "createdDate": "2026-01-01T00:00:00",
}


# Cell 2: fetch_products tests


async def test_fetch_products_with_search_term_uses_search_endpoint(fake_backend):
    # Step 1: capture the outgoing HTTP request and return a valid PagedResult<ProductDto>
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "items": [SAMPLE_PRODUCT_JSON],
                "page": 2,
                "pageSize": 5,
                "totalCount": 6,
                "totalPages": 2,
            },
        )

    fake_backend(handler)

    # Step 2: call fetch_products with a search term and category filter
    result = await fetch_products(
        search_term="  laptop  ",
        category_id=1,
        page_number=2,
        page_size=5,
        is_active=True,
    )

    # Step 3: verify endpoint, camelCase params, and parsed DTO fields
    assert seen["method"] == "GET"
    assert seen["path"] == "/api/products/search"
    assert seen["params"] == {
        "search": "laptop",
        "categoryId": "1",
        "isActive": "true",
        "page": "2",
        "pageSize": "5",
    }
    assert result.total_count == 6
    assert result.page == 2
    assert result.page_size == 5
    assert len(result.items) == 1
    assert result.items[0].name == "Laptop"
    assert result.items[0].stock_quantity == 7
    assert result.items[0].category_name == "Electronics"


async def test_fetch_products_without_search_term_uses_list_endpoint(fake_backend):
    # Step 1: fake GET /api/products response
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "items": [SAMPLE_PRODUCT_JSON],
                "page": 1,
                "pageSize": 10,
                "totalCount": 1,
                "totalPages": 1,
            },
        )

    fake_backend(handler)

    # Step 2: call fetch_products with an empty search term (catalog browse)
    result = await fetch_products(search_term="   ")

    # Step 3: verify it routed to /api/products (not /api/products/search)
    assert seen["path"] == "/api/products"
    assert "search" not in seen["params"]
    assert seen["params"]["isActive"] == "true"
    assert len(result.items) == 1


# Cell 3: fetch_product_by_id tests


async def test_fetch_product_by_id_returns_validated_product(fake_backend):
    # Step 1: fake GET /api/products/1
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        return httpx.Response(200, json=SAMPLE_PRODUCT_JSON)

    fake_backend(handler)

    # Step 2: call fetch_product_by_id
    product = await fetch_product_by_id(1)

    # Step 3: verify route and parsed fields
    assert seen["path"] == "/api/products/1"
    assert product.id == 1
    assert product.price == 2500.0
    assert product.is_active is True


async def test_fetch_product_by_id_raises_not_found_on_404(fake_backend):
    # Step 1: fake 404 ProblemDetails from ASP.NET Core
    fake_backend(
        lambda request: httpx.Response(
            404,
            json={"status": 404, "title": "Resource not found", "detail": "Product 999 was not found."},
        )
    )

    # Step 2 & 3: expect BackendNotFoundError
    with pytest.raises(BackendNotFoundError):
        await fetch_product_by_id(999)


# Cell 4: fetch_categories tests


async def test_fetch_categories_returns_validated_list(fake_backend):
    # Step 1: fake GET /api/categories?isActive=true
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json=[SAMPLE_CATEGORY_JSON])

    fake_backend(handler)

    # Step 2: call fetch_categories
    categories = await fetch_categories(is_active=True)

    # Step 3: verify route, filter param, and parsed DTO
    assert seen["path"] == "/api/categories"
    assert seen["params"] == {"isActive": "true"}
    assert len(categories) == 1
    assert categories[0].id == 1
    assert categories[0].name == "Electronics"


# Cell 5: error handling and response validation tests


async def test_backend_connection_refused_raises_unavailable(fake_backend):
    # Step 1: simulate ASP.NET Core backend being offline
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    fake_backend(refused)

    # Step 2 & 3: expect BackendUnavailableError
    with pytest.raises(BackendUnavailableError):
        await fetch_categories()


async def test_backend_timeout_raises_timeout_error(fake_backend):
    # Step 1: simulate a slow backend timeout
    def timed_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    fake_backend(timed_out)

    # Step 2 & 3: expect BackendTimeoutError
    with pytest.raises(BackendTimeoutError):
        await fetch_products(search_term="laptop")


async def test_backend_400_raises_validation_error(fake_backend):
    # Step 1: simulate ASP.NET Core FluentValidation 400 response
    fake_backend(lambda request: httpx.Response(400, json={"title": "Validation failed"}))

    # Step 2 & 3: expect BackendValidationError
    with pytest.raises(BackendValidationError):
        await fetch_products(search_term="laptop", page_size=999)


async def test_backend_500_raises_backend_api_error(fake_backend):
    # Step 1: simulate an internal server error from backend
    fake_backend(lambda request: httpx.Response(500, json={"title": "Server error"}))

    # Step 2 & 3: expect BackendApiError
    with pytest.raises(BackendApiError):
        await fetch_categories()


async def test_invalid_json_raises_response_error(fake_backend):
    # Step 1: simulate a non-JSON body
    fake_backend(lambda request: httpx.Response(200, text="<html>not json</html>"))

    # Step 2 & 3: expect BackendResponseError
    with pytest.raises(BackendResponseError):
        await fetch_product_by_id(1)


async def test_unexpected_dto_shape_raises_response_error(fake_backend):
    # Step 1: return valid JSON that is missing required ProductDto fields
    fake_backend(lambda request: httpx.Response(200, json={"id": 1}))

    # Step 2 & 3: expect BackendResponseError
    with pytest.raises(BackendResponseError):
        await fetch_product_by_id(1)


async def test_categories_non_list_payload_raises_response_error(fake_backend):
    # Step 1: return an object instead of a JSON array for /api/categories
    fake_backend(lambda request: httpx.Response(200, json={"items": []}))

    # Step 2 & 3: expect BackendResponseError
    with pytest.raises(BackendResponseError):
        await fetch_categories()
