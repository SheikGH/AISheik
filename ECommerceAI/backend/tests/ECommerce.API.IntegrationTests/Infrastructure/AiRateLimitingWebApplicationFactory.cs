using ECommerce.Application.Abstractions.Ai;
using ECommerce.Infrastructure.Persistence;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ECommerce.API.IntegrationTests.Infrastructure;

/// <summary>
/// Host with a fake AI client and intentionally tiny chat rate limits for 429 tests.
/// </summary>
public sealed class AiRateLimitingWebApplicationFactory : WebApplicationFactory<Program>, IAsyncLifetime
{
    public const string ConnectionString =
        "Server=localhost\\SQLEXPRESS;Database=ECommerceAI_AiRateLimit_Tests;Trusted_Connection=True;MultipleActiveResultSets=true;TrustServerCertificate=True";

    public FakeAiServiceClient FakeAi { get; } = new();

    protected override void ConfigureWebHost(IWebHostBuilder builder)
    {
        builder.UseEnvironment("Development");
        builder.UseSetting("ConnectionStrings:DefaultConnection", ConnectionString);
        builder.UseSetting("Jwt:Issuer", "ECommerceAI.Tests");
        builder.UseSetting("Jwt:Audience", "ECommerceAI.Tests");
        builder.UseSetting("Jwt:Key", CustomWebApplicationFactory.JwtKey);
        builder.UseSetting("Jwt:ExpiryMinutes", "60");
        builder.UseSetting("AiService:BaseUrl", "http://127.0.0.1:9");
        builder.UseSetting("AiService:TimeoutSeconds", "5");
        builder.UseSetting("InternalAiJwt:Issuer", "ECommerceAI.Backend.Tests");
        builder.UseSetting("InternalAiJwt:Audience", "ECommerceAI.AiService.Tests");
        builder.UseSetting("InternalAiJwt:Key", "ECommerceAI-Test-Internal-AI-Key-32chars!");
        builder.UseSetting("InternalAiJwt:ExpiryMinutes", "5");
        builder.UseSetting("DisableHttpsRedirection", "true");
        builder.UseSetting("SeedAdmin:Email", "admin@ecommerce.ai");
        builder.UseSetting("SeedAdmin:Password", "Admin123!");
        builder.UseSetting("SeedAdmin:FullName", "Store Admin");

        // Tiny chat budget so the third request in a test returns 429.
        builder.UseSetting("AiRateLimiting:WindowSeconds", "60");
        builder.UseSetting("AiRateLimiting:HealthPermitLimit", "100");
        builder.UseSetting("AiRateLimiting:ChatPermitLimit", "2");
        builder.UseSetting("AiRateLimiting:KnowledgeAskPermitLimit", "100");
        builder.UseSetting("AiRateLimiting:FeedbackPermitLimit", "100");
        builder.UseSetting("AiRateLimiting:ModelsPermitLimit", "100");
        builder.UseSetting("AiRateLimiting:KnowledgeAdminReadPermitLimit", "100");
        builder.UseSetting("AiRateLimiting:KnowledgeAdminMutationPermitLimit", "100");
        builder.UseSetting("AiRateLimiting:InternalOrdersPermitLimit", "100");
        // Auth stays loose here so chat/register helpers in AI rate tests are not blocked.
        builder.UseSetting("AuthRateLimiting:LoginPermitLimit", "1000");
        builder.UseSetting("AuthRateLimiting:RegisterPermitLimit", "1000");

        builder.ConfigureServices(services =>
        {
            services.RemoveAll<IAiServiceClient>();
            services.AddSingleton<IAiServiceClient>(FakeAi);
        });
    }

    async Task IAsyncLifetime.InitializeAsync()
    {
        await using var scope = Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<ECommerceDbContext>();
        await db.Database.EnsureDeletedAsync();
        await db.Database.MigrateAsync();
    }

    async Task IAsyncLifetime.DisposeAsync()
    {
        await DisposeAsync();
    }
}
