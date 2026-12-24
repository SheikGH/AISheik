# ECommerce Backend API

ASP.NET Core Web API for an e-commerce catalog, shopping cart, and order workflow. The backend is organized as Clean Architecture with CQRS (MediatR), FluentValidation, Entity Framework Core, SQL Server, ASP.NET Core Identity, and JWT Bearer authentication.

## Business domain

The API supports:

- Product and category catalog management (public reads; admin writes)
- Customer registration and login with JWT
- Per-customer shopping cart operations
- Order placement from cart, customer order history, and admin order status updates

Payments, shipping carriers, email, and file storage are **not implemented**.  
AI chatbot / knowledge routes are implemented as an **ASP.NET BFF** that proxies to the Python AI service with a short-lived internal JWT. See [Documentation/12-AI-Proxy-And-Security.md](Documentation/12-AI-Proxy-And-Security.md).

## Technology stack

| Area | Technology |
|------|------------|
| Runtime | .NET 10 (`net10.0`) |
| API | ASP.NET Core Web API |
| Architecture | Clean Architecture + CQRS (MediatR) |
| Validation | FluentValidation + MediatR pipeline behavior |
| ORM / DB | Entity Framework Core 10 + SQL Server |
| Identity | ASP.NET Core Identity (`ApplicationUser` / `IdentityRole<Guid>`) |
| Auth | JWT Bearer (`Microsoft.AspNetCore.Authentication.JwtBearer`) |
| API docs | Swashbuckle / Swagger UI (Development) |
| Tests | xUnit, FluentAssertions (unit), `WebApplicationFactory` (integration) |

## Key features

- Feature folders under `ECommerce.Application` (Auth, Products, Categories, Cart, Orders)
- Soft-delete style deactivation for products and categories (`IsActive`)
- Cart and order ownership bound to JWT `NameIdentifier` / `sub`
- Role-based authorization: `User`, `Admin`
- AI BFF (`/api/ai/*`, `/api/knowledge/*`) with dedicated `InternalAiJwt` (separate from browser `Jwt`)
- Global exception middleware returning RFC 7807-style problem details
- Development-time EF migrations and identity/admin seeding
- Catalog seed data via EF `HasData` in entity configurations / migrations

## Architecture overview

```
API  →  Application (MediatR handlers)  →  Domain entities
                ↓
         Infrastructure (EF Core, Identity, JWT)
```

See [Documentation/01-Architecture.md](Documentation/01-Architecture.md) for layer responsibilities, DI, and request lifecycle.

## Solution structure

```
backend/
├── ECommerce.slnx
├── README.md
├── Documentation/
├── src/
│   ├── ECommerce.API/
│   ├── ECommerce.Application/
│   ├── ECommerce.Domain/
│   └── ECommerce.Infrastructure/
└── tests/
    ├── ECommerce.API.IntegrationTests/
    ├── ECommerce.Application.UnitTests/
    └── ECommerce.Domain.UnitTests/
```

## Prerequisites

- .NET 10 SDK
- SQL Server (local development commonly uses `localhost\SQLEXPRESS`)
- Optional: EF Core tools (`dotnet tool install --global dotnet-ef`)

## Installation

```powershell
cd backend
dotnet restore ECommerce.slnx
dotnet build ECommerce.slnx
```

## Configuration and environment variables

Primary configuration lives in:

- `src/ECommerce.API/appsettings.json`
- `src/ECommerce.API/appsettings.Development.json`

Sensitive values should be overridden with user secrets or environment variables. Use placeholders in shared docs/config:

| Key | Purpose | Example placeholder |
|-----|---------|---------------------|
| `ConnectionStrings:DefaultConnection` | SQL Server connection | `Server=YOUR_SERVER;Database=ECommerceAI;Trusted_Connection=True;...` |
| `Jwt:Issuer` | Token issuer | `ECommerceAI` |
| `Jwt:Audience` | Token audience | `ECommerceAI.Clients` |
| `Jwt:Key` | HMAC signing key (min 32 chars) | `YOUR_DEV_SIGNING_KEY_AT_LEAST_32_CHARS` |
| `Jwt:ExpiryMinutes` | Token lifetime | `120` |
| `AiService:BaseUrl` | Python AI service URL | `http://127.0.0.1:8001` |
| `AiService:TimeoutSeconds` | Outbound AI timeout | `120` |
| `InternalAiJwt:Issuer` | Internal AI issuer | `ECommerceAI.Backend` |
| `InternalAiJwt:Audience` | Internal AI audience | `ECommerceAI.AiService` |
| `InternalAiJwt:Key` | Dedicated internal HMAC key (min 32 chars) | `YOUR_DEDICATED_INTERNAL_AI_KEY_AT_LEAST_32_CHARS` |
| `InternalAiJwt:ExpiryMinutes` | Internal token lifetime | `5` |
| `AiRateLimiting:*` | Per-user AI/knowledge BFF rate limits | see `appsettings.json` |
| `SeedAdmin:Email` | Dev admin email | `admin@example.com` |
| `SeedAdmin:Password` | Dev admin password | `YOUR_ADMIN_PASSWORD` |
| `SeedAdmin:FullName` | Dev admin display name | `Store Admin` |
| `DisableHttpsRedirection` | Skip HTTPS redirect (useful for local HTTP + Bearer) | `true` |

Environment variable form (double underscore):

```text
ConnectionStrings__DefaultConnection=...
Jwt__Key=...
SeedAdmin__Password=...
```

Full details: [Documentation/07-Configuration.md](Documentation/07-Configuration.md).

## Database setup and migrations

Migrations are in `src/ECommerce.Infrastructure/Persistence/Migrations`.

In **Development**, `Program.cs` runs:

1. `db.Database.MigrateAsync()`
2. `IdentityDataSeeder.SeedAsync(...)` (roles + seed admin)

Apply manually:

```powershell
cd backend
dotnet ef database update `
  --project src/ECommerce.Infrastructure/ECommerce.Infrastructure.csproj `
  --startup-project src/ECommerce.API/ECommerce.API.csproj
```

See [Documentation/04-Database.md](Documentation/04-Database.md).

## How to run

```powershell
cd backend
dotnet run --project src/ECommerce.API/ECommerce.API.csproj --launch-profile http
```

Launch profiles (`Properties/launchSettings.json`):

| Profile | URLs |
|---------|------|
| `http` | `http://localhost:5006` |
| `https` | `https://localhost:7076` and `http://localhost:5006` |

## API documentation and Swagger

Swagger UI is enabled only when `ASPNETCORE_ENVIRONMENT=Development`:

- UI: `http://localhost:5006/swagger`
- OpenAPI document: available via Swashbuckle (`/swagger/v1/swagger.json`)

Swagger is configured with a Bearer JWT security definition.

Endpoint catalog: [Documentation/03-API-Endpoints.md](Documentation/03-API-Endpoints.md).

## Authentication instructions

1. `POST /api/auth/register` or `POST /api/auth/login`
2. Copy `token` from `AuthResponseDto`
3. Send `Authorization: Bearer <token>` on protected endpoints
4. Roles:
   - New registrations receive `User`
   - Seeded admin receives `Admin` (from `SeedAdmin` config)
   - Catalog mutations and admin order APIs require `Admin`
   - Cart and customer order APIs require `User`

Details: [Documentation/06-Authentication-Authorization.md](Documentation/06-Authentication-Authorization.md).

## Build and deployment

```powershell
dotnet build ECommerce.slnx -c Release
dotnet publish src/ECommerce.API/ECommerce.API.csproj -c Release -o ./publish
```

Docker, IIS, Azure-specific assets, and health-check endpoints are **not identified** in the current source code. See [Documentation/09-Deployment.md](Documentation/09-Deployment.md).

## Testing

```powershell
cd backend
dotnet test ECommerce.slnx
```

Integration tests use SQL Server database `ECommerceAI_Tests` (see `CustomWebApplicationFactory`). Details: [Documentation/10-Testing.md](Documentation/10-Testing.md).

## Documentation index

| Document | Description |
|----------|-------------|
| [01-Architecture](Documentation/01-Architecture.md) | Layers, DI, request lifecycle |
| [02-Project-Structure](Documentation/02-Project-Structure.md) | Folders and key types |
| [03-API-Endpoints](Documentation/03-API-Endpoints.md) | Full endpoint reference |
| [04-Database](Documentation/04-Database.md) | EF model, ERD, migrations |
| [05-Business-Logic](Documentation/05-Business-Logic.md) | Rules and workflows |
| [06-Authentication-Authorization](Documentation/06-Authentication-Authorization.md) | JWT and roles |
| [07-Configuration](Documentation/07-Configuration.md) | Settings and env vars |
| [08-Integrations](Documentation/08-Integrations.md) | Packages and external services |
| [09-Deployment](Documentation/09-Deployment.md) | Build and production notes |
| [10-Testing](Documentation/10-Testing.md) | Test projects and coverage gaps |
| [11-Developer-Guide](Documentation/11-Developer-Guide.md) | How to extend the API |
| [12-AI-Proxy-And-Security](Documentation/12-AI-Proxy-And-Security.md) | AI BFF, internal JWT, limitations |
