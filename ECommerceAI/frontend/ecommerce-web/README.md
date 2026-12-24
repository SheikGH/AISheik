# ECommerceAI Web

Angular customer storefront and admin console for the ASP.NET Core E-Commerce API in this repository.

## Purpose

`ecommerce-web` provides:

- Public product and category browsing
- Customer registration, login, cart, checkout, and order history
- Admin dashboard for products, categories, and order status management

Business domain: online retail catalog, shopping cart, and order fulfillment.

## Technology stack

| Technology | Version / notes (from project files) |
|------------|--------------------------------------|
| Angular | `^21.2.0` (`@angular/core` and related packages) |
| Angular CLI / build | `@angular/cli` / `@angular/build` `^21.2.30` |
| TypeScript | `~5.9.2` |
| RxJS | `~7.8.0` |
| Package manager | **npm** (`packageManager`: `npm@11.6.2`) |
| UI | Tailwind CSS v4 (`tailwindcss` `^4.3.5`, `@tailwindcss/postcss`) |
| Icons | `lucide-angular` `^1.0.0` |
| State | Angular **Signals** + RxJS `HttpClient` (no NgRx/NGXS) |
| Forms | Reactive Forms (`@angular/forms`) |
| Testing | Vitest via `@angular/build:unit-test` + `jsdom` |
| Architecture | Standalone components (no `NgModule` app shell) |

Node.js: project README historically targets **Node.js 20+**. No explicit `engines` field is set on this package itself.

## Main features

| Area | Capabilities |
|------|----------------|
| Storefront | Home, product list/search/filter, product detail, category products |
| Auth | Register, login, logout, JWT session in `localStorage` |
| Shopping | Cart, checkout (`POST /orders`), customer order list/detail |
| Admin | Dashboard counts, product CRUD, category CRUD, order list/status |
| Cross-cutting | Auth + error interceptors, role guards (`User` / `Admin`), toast notifications |

## Architecture (summary)

- Bootstrap: `src/main.ts` → `App` + `appConfig`
- Routing: lazy-loaded feature route files under `src/app/features/**`
- Layouts: `CustomerLayout`, `AdminLayout`
- Core: services, models, guards, interceptors, config
- Shared: reusable UI components and utilities

See [Documentation/01-Architecture.md](./Documentation/01-Architecture.md).

## Project structure

```
frontend/ecommerce-web/
├── Documentation/          # Technical documentation (this set)
├── public/                 # Static assets (e.g. favicon)
├── src/
│   ├── app/
│   │   ├── core/           # Auth, HTTP, models, guards, interceptors
│   │   ├── features/       # Feature pages and feature routes
│   │   ├── layouts/        # Customer and admin shells
│   │   └── shared/         # UI components and helpers
│   ├── environments/       # Dev/prod environment files
│   ├── index.html
│   ├── main.ts
│   └── styles.css          # Tailwind entry
├── angular.json
├── proxy.conf.json         # Dev proxy /api → backend
├── package.json
└── README.md
```

Full tree: [Documentation/02-Project-Structure.md](./Documentation/02-Project-Structure.md).

## Prerequisites

- Node.js 20+ recommended
- npm 11.x (lockfile package manager is `npm@11.6.2`)
- Backend API available (default `http://localhost:5006`)

## Installation

```bash
cd frontend/ecommerce-web
npm install
```

## Environment configuration

| File | `production` | `apiBaseUrl` | `aiApiBaseUrl` / `knowledgeApiBaseUrl` |
|------|--------------|--------------|----------------------------------------|
| `src/environments/environment.development.ts` | `false` | `/api` (proxied) | `/api/ai`, `/api/knowledge` |
| `src/environments/environment.ts` | `true` | `http://localhost:5006/api` | `http://localhost:5006/api/ai`, `.../knowledge` |

Dev serve replaces production env with development via `angular.json` `fileReplacements`.

Proxy: `proxy.conf.json` forwards `/api` → `http://localhost:5006` (AI included). Never point the browser at Python `:8001`.

Do not commit secrets. Seed admin credentials live in backend config only—not in this Angular app.

## Run (development)

```bash
# Terminal 1 – backend (from repo backend folder)
dotnet run --project src/ECommerce.API --launch-profile http

# Terminal 2 – AI service (from repo ai-service folder; bind localhost)
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001

# Terminal 3 – frontend
npm start
```

App URL: `http://localhost:4200`. Sign in before using the chatbot.

## Production build

```bash
npm run build
```

Output: `dist/ecommerce-web` (Angular application builder).  
Update `environment.ts` `apiBaseUrl` for non-local hosts before deploying.

## Tests

```bash
npm test
```

Uses Angular unit-test builder (Vitest). Details: [Documentation/13-Testing.md](./Documentation/13-Testing.md).

## API backend

Frontend services call `${environment.apiBaseUrl}/...` for:

- `/auth`, `/products`, `/categories`, `/cart`, `/orders`

AI/knowledge use `${environment.aiApiBaseUrl}` / `${environment.knowledgeApiBaseUrl}` (ASP.NET BFF).

Mapping details: [Documentation/07-API-Integration.md](./Documentation/07-API-Integration.md)  
Security architecture: [`../../docs/ai-security-architecture.md`](../../docs/ai-security-architecture.md)

## Deployment

See [Documentation/14-Build-And-Deployment.md](./Documentation/14-Build-And-Deployment.md).  
SPA hosts must fall back unknown paths to `index.html`.

## Useful commands

| Command | Purpose |
|---------|---------|
| `npm start` | `ng serve` (dev, proxy enabled) |
| `npm run build` | Production build |
| `npm run watch` | Dev build watch |
| `npm test` | Unit tests |
| `npx ng generate ...` | Schematics (follow project conventions) |

## Documentation index

| Document | Description |
|----------|-------------|
| [01-Architecture](./Documentation/01-Architecture.md) | Architecture and data flow |
| [02-Project-Structure](./Documentation/02-Project-Structure.md) | Folders and files |
| [03-Features-And-Modules](./Documentation/03-Features-And-Modules.md) | Features |
| [04-Routing-And-Navigation](./Documentation/04-Routing-And-Navigation.md) | Routes and guards |
| [05-Components-And-UI](./Documentation/05-Components-And-UI.md) | Components |
| [06-Services-And-Data-Flow](./Documentation/06-Services-And-Data-Flow.md) | Services and state |
| [07-API-Integration](./Documentation/07-API-Integration.md) | HTTP APIs |
| [08-Authentication-And-Authorization](./Documentation/08-Authentication-And-Authorization.md) | Auth/roles |
| [09-Forms-And-Validation](./Documentation/09-Forms-And-Validation.md) | Forms |
| [10-State-Management](./Documentation/10-State-Management.md) | Signals / local state |
| [11-Configuration-And-Environment](./Documentation/11-Configuration-And-Environment.md) | Config |
| [12-UI-Design-And-Styles](./Documentation/12-UI-Design-And-Styles.md) | Tailwind / UI |
| [13-Testing](./Documentation/13-Testing.md) | Tests |
| [14-Build-And-Deployment](./Documentation/14-Build-And-Deployment.md) | Build/deploy |
| [15-Developer-Guide](./Documentation/15-Developer-Guide.md) | How to extend |
| [CHANGELOG](./CHANGELOG.md) | Change history (limited) |
| [DECISIONS](./DECISIONS.md) | Architectural decisions |
| [KNOWN-ISSUES](./KNOWN-ISSUES.md) | Debt and gaps |

## AI Chatbot Integration

The storefront includes a floating AI Shopping Assistant widget (`src/app/features/ai-chatbot/`) which talks only to the ASP.NET Core API (port `5006`); the API calls the AI service on the server side with an internal JWT. The user must be signed in (JWT is attached by the auth interceptor).

- **Proxy:** `proxy.conf.json` forwards `/api` (including `/api/ai` and `/api/knowledge`) to `http://localhost:5006` during `npm start`.
- **Environment:** `aiApiBaseUrl` / `knowledgeApiBaseUrl` target ASP.NET only — never Python `:8001`.
- **Capabilities:** Open/close chat widget, multi-turn conversation history & `conversation_id` tracking, suggested prompts, typing indicator, inline error display with retry, conversation clear, and optional LangSmith thumbs when tracing is on.
- **Admin knowledge:** `/admin/knowledge` uses Admin role JWT via `/api/knowledge/*` (no browser `X-Admin-Key`).
- **Security docs:** [`../../docs/ai-security-architecture.md`](../../docs/ai-security-architecture.md), backend [12-AI-Proxy-And-Security](../../backend/Documentation/12-AI-Proxy-And-Security.md).

