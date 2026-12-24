using System.Net;
using System.Text.Json;
using ECommerce.API.IntegrationTests.Infrastructure;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

/// <summary>
/// Each test builds a fresh host so in-memory IP rate-limit buckets do not leak across cases.
/// </summary>
public class HealthRateLimitingTests
{
    [Fact]
    public async Task Health_returns_429_after_configured_ip_budget()
    {
        await using var factory = await CreateFactoryAsync();
        var client = factory.CreateClient();

        for (var i = 0; i < 2; i++)
        {
            var ok = await client.SendAsync(ApiTestBase.Request(HttpMethod.Get, "/api/ai/health"));
            ok.StatusCode.Should().Be(HttpStatusCode.OK);
        }

        var limited = await client.SendAsync(ApiTestBase.Request(HttpMethod.Get, "/api/ai/health"));
        limited.StatusCode.Should().Be(HttpStatusCode.TooManyRequests);
        limited.Headers.Contains("Retry-After").Should().BeTrue();

        using var document = JsonDocument.Parse(await limited.Content.ReadAsStringAsync());
        var body = document.RootElement;
        body.GetProperty("type").GetString().Should().Be("https://httpstatuses.com/429");
        body.GetProperty("title").GetString().Should().Be("Too Many Requests");
        body.GetProperty("status").GetInt32().Should().Be((int)HttpStatusCode.TooManyRequests);
        body.GetProperty("detail").GetString().Should().Be("Rate limit exceeded. Please retry later.");
        body.GetProperty("instance").GetString().Should().Be("/api/ai/health");
        body.GetProperty("traceId").GetString().Should().NotBeNullOrWhiteSpace();
    }

    [Fact]
    public async Task Health_under_budget_still_uses_service_caller()
    {
        await using var factory = await CreateFactoryAsync();
        var client = factory.CreateClient();

        var response = await client.SendAsync(ApiTestBase.Request(HttpMethod.Get, "/api/ai/health"));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        factory.FakeAi.LastCaller.Should().NotBeNull();
        factory.FakeAi.LastCaller!.IsServiceCall.Should().BeTrue();
    }

    private static async Task<HealthRateLimitingWebApplicationFactory> CreateFactoryAsync()
    {
        var factory = new HealthRateLimitingWebApplicationFactory();
        await ((IAsyncLifetime)factory).InitializeAsync();
        return factory;
    }
}
