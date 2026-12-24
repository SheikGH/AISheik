"""
Independent unit tests for the three read-only MCP catalog tools:
  - search_products      (app/tools/product_tools.py)
  - get_product_details  (app/tools/product_tools.py)
  - get_categories       (app/tools/category_tools.py)

All backend HTTP calls are mocked via httpx.MockTransport (fake_backend fixture).
No running ASP.NET Core API or SQL Server is required.
"""

# Cell 1: imports and sample ASP.NET Core DTO payloads
import httpx
import pytest

from app import config
from app.tools.category_tools import get_categories
from app.tools.product_tools import get_product_details, search_products

LAPTOP_DTO = {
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

OUT_OF_STOCK_DTO = {
    "id": 2,
    "name": "Gaming Mouse",
    "description": "Ergonomic optical mouse",
    "price": 75.0,
    "stockQuantity": 0,
    "categoryId": 1,
    "categoryName": "Electronics",
    "imageUrl": None,
    "createdDate": "2026-01-01T00:00:00",
    "updatedDate": None,
    "isActive": True,
}

ELECTRONICS_DTO = {
    "id": 1,
    "name": "Electronics",
    "description": "Devices and accessories",
    "isActive": True,
    "createdDate": "2026-01-01T00:00:00",
}

BOOKS_DTO = {
    "id": 3,
    "name": "Books",
    "description": "Books and reading",
    "isActive": True,
    "createdDate": "2026-01-01T00:00:00",
}


# Cell 2: search_products — happy paths, empty results, availability, truncation


async def test_search_products_returns_formatted_products_and_pagination(fake_backend):
    # Step 1: fake backend returns 2 products (one in stock, one out of stock)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "items": [LAPTOP_DTO, OUT_OF_STOCK_DTO],
                "page": 1,
                "pageSize": 5,
                "totalCount": 2,
                "totalPages": 1,
            },
        )

    fake_backend(handler)

    # Step 2: run search_products tool
    result = await search_products(
        search_term="laptop",
        category_id=1,
        page_number=1,
        page_size=5,
    )

    # Step 3: verify endpoint, real fields, and accurate in_stock derivation
    assert seen["path"] == "/api/products/search"
    assert seen["params"]["isActive"] == "true"
    assert result["total_count"] == 2
    assert result["page_number"] == 1
    assert result["page_size"] == 5
    assert result["message"] == "Found 2 product(s)."

    first, second = result["products"]
    assert first["product_id"] == 1
    assert first["name"] == "Laptop"
    assert first["price"] == 2500.0
    assert first["category_name"] == "Electronics"
    assert first["stock_quantity"] == 7
    assert first["in_stock"] is True

    assert second["product_id"] == 2
    assert second["stock_quantity"] == 0
    assert second["in_stock"] is False


async def test_search_products_empty_term_browses_active_catalog(fake_backend):
    # Step 1: fake GET /api/products response
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "items": [LAPTOP_DTO],
                "page": 1,
                "pageSize": config.DEFAULT_PAGE_SIZE,
                "totalCount": 1,
                "totalPages": 1,
            },
        )

    fake_backend(handler)

    # Step 2: call search_products with default empty search_term
    result = await search_products()

    # Step 3: verify it called /api/products with default page size
    assert seen["path"] == "/api/products"
    assert seen["params"]["pageSize"] == str(config.DEFAULT_PAGE_SIZE)
    assert len(result["products"]) == 1


async def test_search_products_handles_empty_results_cleanly(fake_backend):
    # Step 1: fake backend returns zero matching products
    fake_backend(
        lambda request: httpx.Response(
            200,
            json={
                "items": [],
                "page": 1,
                "pageSize": 10,
                "totalCount": 0,
                "totalPages": 0,
            },
        )
    )

    # Step 2: search for a product that does not exist
    result = await search_products(search_term="spaceship")

    # Step 3: verify clean empty response (no error, no fabricated items)
    assert "error" not in result
    assert result["products"] == []
    assert result["total_count"] == 0
    assert result["message"] == "No matching products were found."


async def test_search_products_truncates_very_long_descriptions(fake_backend):
    # Step 1: fake backend product with a 900-character description
    long_dto = {**LAPTOP_DTO, "description": "A" * 900}
    fake_backend(
        lambda request: httpx.Response(
            200,
            json={
                "items": [long_dto],
                "page": 1,
                "pageSize": 10,
                "totalCount": 1,
                "totalPages": 1,
            },
        )
    )

    # Step 2: call search_products
    result = await search_products(search_term="laptop")

    # Step 3: verify description was bounded to protect LLM context
    description = result["products"][0]["description"]
    assert description.endswith("...")
    assert len(description) <= 503


# Cell 3: search_products — invalid parameter validation (no backend call made)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"search_term": "x" * 201},  # exceeds max 200 chars
        {"category_id": 0},          # category_id must be >= 1
        {"category_id": -3},         # negative category_id
        {"category_id": True},       # bool rejected as int
        {"page_number": 0},          # page_number must be >= 1
        {"page_number": False},      # bool rejected as int
        {"page_size": 0},            # page_size must be >= 1
        {"page_size": 21},           # exceeds MAX_PAGE_SIZE (20)
        {"page_size": True},         # bool rejected as int
        {"search_term": 123},        # non-string search_term
    ],
)
async def test_search_products_rejects_invalid_parameters(fake_backend, kwargs):
    # Step 1: fail the test if any HTTP request is accidentally sent for invalid inputs
    def should_not_call(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Backend should not be called when inputs are invalid")

    fake_backend(should_not_call)

    # Step 2: call search_products with invalid inputs
    result = await search_products(**kwargs)

    # Step 3: verify structured validation_error returned
    assert result["error"] is True
    assert result["error_type"] == "validation_error"
    assert isinstance(result["message"], str) and result["message"]


# Cell 4: get_product_details — found, not found, invalid ID


async def test_get_product_details_returns_full_verified_fields(fake_backend):
    # Step 1: fake GET /api/products/1
    fake_backend(lambda request: httpx.Response(200, json=LAPTOP_DTO))

    # Step 2: fetch details for product 1
    result = await get_product_details(product_id=1)

    # Step 3: verify full ProductDto fields and availability
    assert result["found"] is True
    assert result["message"] == "Product details retrieved."
    product = result["product"]
    assert product["product_id"] == 1
    assert product["name"] == "Laptop"
    assert product["price"] == 2500.0
    assert product["stock_quantity"] == 7
    assert product["in_stock"] is True
    assert product["image_url"] == "https://example.com/laptop.jpg"
    assert product["created_date"] == "2026-01-01T00:00:00"
    assert product["updated_date"] == "2026-11-21T20:43:30.1945914"


async def test_get_product_details_inactive_product_is_not_in_stock(fake_backend):
    # Step 1: inactive product with positive stock should still report in_stock=False
    inactive_dto = {**LAPTOP_DTO, "isActive": False, "stockQuantity": 10}
    fake_backend(lambda request: httpx.Response(200, json=inactive_dto))

    # Step 2: call tool
    result = await get_product_details(product_id=1)

    # Step 3: verify in_stock is False when is_active is False
    assert result["found"] is True
    assert result["product"]["is_active"] is False
    assert result["product"]["in_stock"] is False


async def test_get_product_details_returns_not_found_on_404(fake_backend):
    # Step 1: fake 404 from ASP.NET Core
    fake_backend(lambda request: httpx.Response(404, json={"title": "Resource not found"}))

    # Step 2: call tool for missing product ID
    result = await get_product_details(product_id=999)

    # Step 3: verify clean found=False payload (not an unexpected error)
    assert result == {
        "found": False,
        "product": None,
        "message": "Product 999 was not found.",
    }


@pytest.mark.parametrize("bad_id", [0, -1, True, False, "abc"])
async def test_get_product_details_rejects_invalid_product_id(fake_backend, bad_id):
    # Step 1: ensure invalid IDs never reach the backend
    def should_not_call(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Backend should not be called for invalid product_id")

    fake_backend(should_not_call)

    # Step 2: call tool with bad_id
    result = await get_product_details(product_id=bad_id)

    # Step 3: verify structured validation_error
    assert result["error"] is True
    assert result["error_type"] == "validation_error"


# Cell 5: get_categories — active list and empty list


async def test_get_categories_returns_active_categories(fake_backend):
    # Step 1: fake GET /api/categories?isActive=true
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json=[BOOKS_DTO, ELECTRONICS_DTO])

    fake_backend(handler)

    # Step 2: call get_categories
    result = await get_categories()

    # Step 3: verify request and formatted category items
    assert seen["path"] == "/api/categories"
    assert seen["params"] == {"isActive": "true"}
    assert result["total_count"] == 2
    assert result["message"] == "Found 2 active category(ies)."
    assert result["categories"] == [
        {
            "category_id": 3,
            "name": "Books",
            "description": "Books and reading",
            "is_active": True,
        },
        {
            "category_id": 1,
            "name": "Electronics",
            "description": "Devices and accessories",
            "is_active": True,
        },
    ]


async def test_get_categories_handles_empty_list(fake_backend):
    # Step 1: fake empty category list
    fake_backend(lambda request: httpx.Response(200, json=[]))

    # Step 2: call get_categories
    result = await get_categories()

    # Step 3: verify clean empty response
    assert result == {
        "categories": [],
        "total_count": 0,
        "message": "No active categories were found.",
    }


# Cell 6: backend API unavailable, timeout, and server errors across all tools


async def test_all_tools_handle_backend_unavailable_safely(fake_backend):
    # Step 1: simulate ASP.NET Core backend being offline
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused to http://localhost:5006")

    fake_backend(refused)

    # Step 2: invoke all three tools
    search_result = await search_products(search_term="laptop")
    detail_result = await get_product_details(product_id=1)
    category_result = await get_categories()

    # Step 3: verify every tool returns a safe structured error without leaking internal URLs
    for result in (search_result, detail_result, category_result):
        assert result["error"] is True
        assert result["error_type"] == "backend_unavailable"
        assert "localhost" not in result["message"]
        assert "5006" not in result["message"]


async def test_search_products_handles_backend_timeout(fake_backend):
    # Step 1: simulate a backend read timeout
    def timed_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Backend timed out")

    fake_backend(timed_out)

    # Step 2: call search_products
    result = await search_products(search_term="laptop")

    # Step 3: verify structured backend_timeout error
    assert result["error"] is True
    assert result["error_type"] == "backend_timeout"


async def test_get_categories_handles_backend_500_error(fake_backend):
    # Step 1: simulate an HTTP 500 from ASP.NET Core
    fake_backend(lambda request: httpx.Response(500, json={"title": "Internal Server Error"}))

    # Step 2: call get_categories
    result = await get_categories()

    # Step 3: verify structured backend_error
    assert result["error"] is True
    assert result["error_type"] == "backend_error"
