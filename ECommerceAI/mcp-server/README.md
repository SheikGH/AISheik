# E-Commerce MCP Server

Standalone **Model Context Protocol (MCP)** server for **ECommerceAI**, built with the official Python MCP SDK (`mcp==1.30.0`, `FastMCP`).

It connects the AI service to live product and category data through the existing **ASP.NET Core 10** backend REST APIs—never directly to SQL Server.

---

## Architecture

```text
Python AI Service (MCP Client / LangChain)
          |
          | MCP over stdio (JSON-RPC)
          v
Python MCP Server (mcp-server/)
          |
          | Async HTTPX GET requests
          v
ASP.NET Core 10 Backend API (http://localhost:5006)
          |
          v
SQL Server
```

### Security boundaries
- **Read-only GET endpoints only:** `/api/products`, `/api/products/search`, `/api/products/{id}`, `/api/categories`.
- **No direct database access:** No SQL drivers or connection strings.
- **No private customer/admin endpoints:** `/api/cart`, `/api/orders`, `/api/auth`, and admin write routes are not called.
- **All logs write to `stderr`:** `stdout` is strictly reserved for MCP JSON-RPC frames when running over `stdio`.

### Customer orders are not in this MCP server

This process is **anonymous and shared**. It must never call `/api/orders` or hold a user bearer token.

Ownership-scoped **“my orders”** tools live in **ai-service** instead:

| Where | Tools | Backend |
|-------|--------|---------|
| `mcp-server/` (this README) | Catalog only | Anonymous public GETs |
| `ai-service/app/services/order_tools.py` | `get_my_orders`, `get_my_order_by_id` | Authenticated `GET /api/ai-internal/orders*` with the inbound internal AI JWT |

Design / security notes: [`../docs/order-ownership-tools-design.md`](../docs/order-ownership-tools-design.md).

---

## Registered MCP Tools (Read-Only Allowlist)

| Tool | Backend Endpoint | Parameters |
|------|------------------|------------|
| `search_products` | `GET /api/products/search` (or `GET /api/products` when `search_term` is empty) | `search_term` (optional, max 200), `category_id` (optional, `>= 1`), `page_number` (default `1`), `page_size` (default `10`, max `20`) |
| `get_product_details` | `GET /api/products/{product_id}` | `product_id` (required, `>= 1`) |
| `get_categories` | `GET /api/categories?isActive=true` | None |

---

## Project Layout

```text
mcp-server/
  app/
    config.py                 # Environment settings (.env + defaults)
    server.py                 # FastMCP server entrypoint (stdio)
    services/
      backend_client.py       # Async HTTPX client + Pydantic DTO validation
      exceptions.py           # Typed backend error classes
    tools/
      common.py               # Shared error mapping & safe text truncation
      product_tools.py        # search_products, get_product_details
      category_tools.py       # get_categories
  tests/
    conftest.py                  # Shared httpx.MockTransport fixture
    test_backend_client.py       # Unit tests for backend API client
    test_tools.py                # Unit tests for all 3 MCP tools, validation, errors
    test_server_startup.py       # FastMCP creation, stdio discovery & call_tool tests
    test_integration_backend.py  # Live ASP.NET Core integration test (auto-skips if offline)
  requirements.txt
  .env.example
  README.md
```

---

## Setup

```powershell
cd mcp-server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

### Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `BACKEND_API_BASE_URL` | `http://localhost:5006` | ASP.NET Core backend API base URL |
| `BACKEND_API_TIMEOUT_SECONDS` | `10` | HTTPX request timeout in seconds |
| `MCP_SERVER_NAME` | `ecommerce-mcp-server` | Name advertised during MCP handshake |
| `MCP_TRANSPORT` | `stdio` | MCP transport (`stdio` for local development) |
| `LOG_LEVEL` | `INFO` | Logging verbosity (written to `stderr`) |
| `DEFAULT_PAGE_SIZE` | `10` | Default number of products per page |
| `MAX_PAGE_SIZE` | `20` | Hard cap on products per page returned to the LLM |

---

## Run Standalone

```powershell
cd mcp-server
.\.venv\Scripts\Activate.ps1
python -m app.server
```

*(When started directly over `stdio`, the server waits for MCP JSON-RPC input on `stdin` and logs startup details to `stderr`. Normally, `ai-service` spawns and manages this process automatically.)*

---

## Run Tests

Unit and startup tests mock the backend API with `httpx.MockTransport` — no running ASP.NET Core server or SQL Server is required:

```powershell
cd mcp-server
.\.venv\Scripts\Activate.ps1
pytest -v
```
