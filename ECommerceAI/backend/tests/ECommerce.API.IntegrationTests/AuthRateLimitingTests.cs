using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Infrastructure.Identity;
using FluentAssertions;
using Microsoft.Extensions.DependencyInjection;

namespace ECommerce.API.IntegrationTests;

/// <summary>
/// Each test builds a fresh host so in-memory IP rate-limit buckets do not leak across cases.
/// </summary>
public class AuthRateLimitingTests
{
    [Fact]
    public async Task Register_returns_429_after_configured_ip_budget()
    {
        await using var factory = await CreateFactoryAsync();
        var client = factory.CreateClient();

        for (var i = 0; i < 2; i++)
        {
            var ok = await client.SendAsync(ApiTestBase.Request(
                HttpMethod.Post,
                "/api/auth/register",
                new
                {
                    email = $"reg_{i}_{Guid.NewGuid():N}@example.com",
                    password = "Password1",
                    fullName = "Auth Rate User"
                }));
            ok.StatusCode.Should().Be(HttpStatusCode.Created);
        }

        var limited = await client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/register",
            new
            {
                email = $"reg_over_{Guid.NewGuid():N}@example.com",
                password = "Password1",
                fullName = "Auth Rate User"
            }));

        limited.StatusCode.Should().Be(HttpStatusCode.TooManyRequests);
        limited.Headers.Contains("Retry-After").Should().BeTrue();
    }

    [Fact]
    public async Task Login_returns_429_after_configured_ip_budget()
    {
        await using var factory = await CreateFactoryAsync();
        var client = factory.CreateClient();

        var email = $"login_{Guid.NewGuid():N}@example.com";
        (await client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/register",
            new { email, password = "Password1", fullName = "Login Rate User" })))
            .StatusCode.Should().Be(HttpStatusCode.Created);

        for (var i = 0; i < 2; i++)
        {
            var ok = await client.SendAsync(ApiTestBase.Request(
                HttpMethod.Post,
                "/api/auth/login",
                new { email, password = "Password1" }));
            ok.StatusCode.Should().Be(HttpStatusCode.OK);
        }

        var limited = await client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/login",
            new { email, password = "Password1" }));

        limited.StatusCode.Should().Be(HttpStatusCode.TooManyRequests);
        limited.Headers.Contains("Retry-After").Should().BeTrue();
    }

    [Fact]
    public async Task Login_failure_still_consumes_rate_limit_budget()
    {
        await using var factory = await CreateFactoryAsync();
        var client = factory.CreateClient();

        var email = $"fail_{Guid.NewGuid():N}@example.com";
        (await client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/register",
            new { email, password = "Password1", fullName = "Fail Login User" })))
            .StatusCode.Should().Be(HttpStatusCode.Created);

        for (var i = 0; i < 2; i++)
        {
            var unauthorized = await client.SendAsync(ApiTestBase.Request(
                HttpMethod.Post,
                "/api/auth/login",
                new { email, password = "WrongPassword1" }));
            unauthorized.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
        }

        var limited = await client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/login",
            new { email, password = "Password1" }));

        limited.StatusCode.Should().Be(HttpStatusCode.TooManyRequests);
    }

    private static async Task<AuthRateLimitingWebApplicationFactory> CreateFactoryAsync()
    {
        var factory = new AuthRateLimitingWebApplicationFactory();
        await ((IAsyncLifetime)factory).InitializeAsync();
        await IdentityDataSeeder.SeedAsync(factory.Services);
        return factory;
    }
}
