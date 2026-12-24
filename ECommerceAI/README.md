# AI E-Commerce Assistant

Workspace containing the e-commerce backend API, web frontend, and local AI chatbot service.

## Request flow

```text
Angular (:4200)  →  ASP.NET Core (:5006)  →  Python AI (:8001 localhost)
                         ↓
                    SQL Server
```

Browsers never call the Python service directly. ASP.NET validates the user JWT and forwards a short-lived **internal AI JWT**.

## Backend (ASP.NET Core)

Solution root: [`backend/`](backend/)

- Overview and setup: [`backend/README.md`](backend/README.md)

## Frontend

See [`frontend/ecommerce-web/README.md`](frontend/ecommerce-web/README.md).

## AI service (Python / FastAPI / LangGraph)

Local LLM chatbot with Ollama, RAG (ChromaDB), MCP catalog tools, ownership-scoped order tools, and optional LangSmith:

- Setup and API guide: [`ai-service/README.md`](ai-service/README.md)

## Local startup (typical)

1. SQL Server + `dotnet run` backend (`:5006`) with `AiService` + `InternalAiJwt`
2. AI service on `127.0.0.1:8001` with matching `INTERNAL_AI_JWT_*`
3. `npm start` in `frontend/ecommerce-web` (proxies `/api` → `:5006`)
4. Sign in before using the chatbot
