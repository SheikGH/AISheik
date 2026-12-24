using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Constants;
using ECommerce.Infrastructure.Identity;
using ECommerce.Infrastructure.Persistence;
using FluentAssertions;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace ECommerce.API.IntegrationTests;

[Collection(InternalOrdersRateLimitingCollection.Name)]
public class InternalOrdersRateLimitingTests : IAsyncLifetime
{
    private readonly InternalOrdersRateLimitingWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public InternalOrdersRateLimitingTests(InternalOrdersRateLimitingWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    public async Task InitializeAsync()
    {
        await using var scope = _factory.Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<ECommerceDbContext>();
        await db.Database.EnsureDeletedAsync();
        await db.Database.MigrateAsync();
        await IdentityDataSeeder.SeedAsync(_factory.Services);
    }

    public Task DisposeAsync() => Task.CompletedTask;

    [Fact]
    public async Task Internal_orders_returns_429_with_retry_after_after_budget()
    {
        var user = await RegisterAsync();
        var token = MintInternalToken(user.UserId);

        for (var i = 0; i < 2; i++)
        {
            var ok = await _client.SendAsync(ApiTestBase.Request(
                HttpMethod.Get,
                "/api/ai-internal/orders",
                bearerToken: token));
            ok.StatusCode.Should().Be(HttpStatusCode.OK);
        }

        var limited = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Get,
            "/api/ai-internal/orders",
            bearerToken: token));

        limited.StatusCode.Should().Be(HttpStatusCode.TooManyRequests);
        limited.Headers.Contains("Retry-After").Should().BeTrue();
    }

    [Fact]
    public async Task Internal_orders_rate_limit_buckets_are_per_jwt_subject()
    {
        var userA = await RegisterAsync();
        var userB = await RegisterAsync();
        var tokenA = MintInternalToken(userA.UserId);
        var tokenB = MintInternalToken(userB.UserId);

        for (var i = 0; i < 2; i++)
        {
            (await _client.SendAsync(ApiTestBase.Request(
                HttpMethod.Get,
                "/api/ai-internal/orders",
                bearerToken: tokenA))).StatusCode.Should().Be(HttpStatusCode.OK);
        }

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Get,
            "/api/ai-internal/orders",
            bearerToken: tokenA))).StatusCode.Should().Be(HttpStatusCode.TooManyRequests);

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Get,
            "/api/ai-internal/orders",
            bearerToken: tokenB))).StatusCode.Should().Be(HttpStatusCode.OK);
    }

    private string MintInternalToken(Guid userId)
    {
        using var scope = _factory.Services.CreateScope();
        var tokens = scope.ServiceProvider.GetRequiredService<IInternalAiTokenService>();
        return tokens.CreateToken(new AiCallerContext(
            UserId: userId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));
    }

    private async Task<AuthResponseDto> RegisterAsync()
    {
        var email = $"iorl_{Guid.NewGuid():N}@example.com";
        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/register",
            new { email, password = "Password1", fullName = "Internal Orders Rate User" }));

        response.EnsureSuccessStatusCode();
        return await ApiTestBase.ReadAsync<AuthResponseDto>(response);
    }
}
