# AI E-Commerce Assistant

Workspace containing the e-commerce backend API, web frontend, and local AI chatbot service.

## Request flow

```text
Angular (:4200)  →  ASP.NET Core (:5006)  →  Python AI (:8001 localhost)
                         ↓
                    SQL Server
```

Browsers never call the Python service directly. ASP.NET validates the user JWT and forwards a short-lived **internal AI JWT**.

Security architecture: [`docs/ai-security-architecture.md`](docs/ai-security-architecture.md)  
Phase 6 test results: [`docs/phase6-security-test-results.md`](docs/phase6-security-test-results.md)  
Phase 7 documentation index: [`docs/phase7-documentation.md`](docs/phase7-documentation.md)  
CI + live smoke: [`docs/ci-and-live-smoke.md`](docs/ci-and-live-smoke.md)

## Backend (ASP.NET Core)

Solution root: [`backend/`](backend/)

- Overview and setup: [`backend/README.md`](backend/README.md)
- Architecture and detailed docs: [`backend/Documentation/`](backend/Documentation/)
- AI BFF detail: [`backend/Documentation/12-AI-Proxy-And-Security.md`](backend/Documentation/12-AI-Proxy-And-Security.md)

## Frontend

See [`frontend/ecommerce-web/README.md`](frontend/ecommerce-web/README.md).

## AI service (Python / FastAPI / LangGraph)

Local LLM chatbot with Ollama, RAG (ChromaDB), MCP catalog tools, ownership-scoped order tools, and optional LangSmith:

- Setup and API guide: [`ai-service/README.md`](ai-service/README.md)
- Order tools design: [`docs/order-ownership-tools-design.md`](docs/order-ownership-tools-design.md)
- Phase / learning notes: [`ai-service/docs/`](ai-service/docs/)

## Local startup (typical)

1. SQL Server + `dotnet run` backend (`:5006`) with `AiService` + `InternalAiJwt`
2. AI service on `127.0.0.1:8001` with matching `INTERNAL_AI_JWT_*`
3. `npm start` in `frontend/ecommerce-web` (proxies `/api` → `:5006`)
4. Sign in before using the chatbot
