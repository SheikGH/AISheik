using ECommerce.Application.Abstractions.Ai;
using ECommerce.Infrastructure.Persistence;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ECommerce.API.IntegrationTests.Infrastructure;

/// <summary>
/// Same as CustomWebApplicationFactory but replaces the real AI HTTP client with a fake.
/// Uses a separate test database so it can run beside the main API collection.
/// </summary>
public sealed class AiProxyWebApplicationFactory : WebApplicationFactory<Program>, IAsyncLifetime
{
    public const string ConnectionString =
        "Server=localhost\\SQLEXPRESS;Database=ECommerceAI_AiProxy_Tests;Trusted_Connection=True;MultipleActiveResultSets=true;TrustServerCertificate=True";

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
        builder.UseSetting("AiRateLimiting:HealthPermitLimit", "1000");
        builder.UseSetting("AiRateLimiting:ChatPermitLimit", "1000");
        builder.UseSetting("AiRateLimiting:KnowledgeAskPermitLimit", "1000");
        builder.UseSetting("AiRateLimiting:FeedbackPermitLimit", "1000");
        builder.UseSetting("AiRateLimiting:ModelsPermitLimit", "1000");
        builder.UseSetting("AiRateLimiting:KnowledgeAdminReadPermitLimit", "1000");
        builder.UseSetting("AiRateLimiting:KnowledgeAdminMutationPermitLimit", "1000");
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
