using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.DTOs;
using ECommerce.Infrastructure.Identity;
using ECommerce.Infrastructure.Persistence;
using FluentAssertions;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace ECommerce.API.IntegrationTests;

[Collection(AiRateLimitingCollection.Name)]
public class AiRateLimitingTests : IAsyncLifetime
{
    private readonly AiRateLimitingWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public AiRateLimitingTests(AiRateLimitingWebApplicationFactory factory)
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
    public async Task Chat_returns_429_after_configured_user_budget()
    {
        var user = await RegisterAsync();

        for (var i = 0; i < 2; i++)
        {
            var ok = await _client.SendAsync(ApiTestBase.Request(
                HttpMethod.Post,
                "/api/ai/chat",
                new { message = $"hello-{i}" },
                bearerToken: user.Token));
            ok.StatusCode.Should().Be(HttpStatusCode.OK);
        }

        var limited = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "over-budget" },
            bearerToken: user.Token));

        limited.StatusCode.Should().Be(HttpStatusCode.TooManyRequests);
        limited.Headers.Contains("Retry-After").Should().BeTrue();
    }

    [Fact]
    public async Task Chat_rate_limit_buckets_are_per_verified_user()
    {
        var userA = await RegisterAsync();
        var userB = await RegisterAsync();

        for (var i = 0; i < 2; i++)
        {
            (await _client.SendAsync(ApiTestBase.Request(
                HttpMethod.Post,
                "/api/ai/chat",
                new { message = $"a-{i}" },
                bearerToken: userA.Token))).StatusCode.Should().Be(HttpStatusCode.OK);
        }

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "a-over" },
            bearerToken: userA.Token))).StatusCode.Should().Be(HttpStatusCode.TooManyRequests);

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "b-still-ok" },
            bearerToken: userB.Token))).StatusCode.Should().Be(HttpStatusCode.OK);
    }

    [Fact]
    public async Task Chat_without_jwt_still_returns_401_not_429()
    {
        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "no-auth" }));

        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task Knowledge_ingest_with_user_jwt_still_returns_403()
    {
        var user = await RegisterAsync();
        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/knowledge/ingest",
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.Forbidden);
    }

    private async Task<AuthResponseDto> RegisterAsync()
    {
        var email = $"rl_{Guid.NewGuid():N}@example.com";
        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/register",
            new { email, password = "Password1", fullName = "Rate Limit User" }));

        response.EnsureSuccessStatusCode();
        return await ApiTestBase.ReadAsync<AuthResponseDto>(response);
    }
}
