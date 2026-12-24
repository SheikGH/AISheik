using System.Net;
using System.Text.Json;
using ECommerce.API.IntegrationTests.Infrastructure;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

public class AiProxyAuthTests : ApiTestBase
{
    public AiProxyAuthTests(CustomWebApplicationFactory factory) : base(factory)
    {
    }

    [Fact]
    public async Task Chat_without_jwt_returns_401()
    {
        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "Hello" }));

        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task Knowledge_ingest_without_jwt_returns_401()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Post, "/api/knowledge/ingest"));
        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task Knowledge_ingest_with_user_jwt_returns_403()
    {
        var user = await RegisterAsync();
        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/knowledge/ingest",
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.Forbidden);
    }

    [Fact]
    public async Task Chat_with_user_jwt_forwards_when_ai_unreachable_returns_503()
    {
        // Phase 10 Unit 7B: real AiServiceClient → closed port → ProblemDetails 503.
        var user = await RegisterAsync();
        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "Hello" },
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.ServiceUnavailable);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        doc.RootElement.GetProperty("title").GetString().Should().Be("Service unavailable");
        doc.RootElement.GetProperty("detail").GetString()
            .Should().Be("The AI service is unavailable. Please try again later.");
        doc.RootElement.TryGetProperty("traceId", out _).Should().BeTrue();
    }

    [Fact]
    public async Task Health_is_anonymous_and_returns_503_when_ai_unreachable()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Get, "/api/ai/health"));
        response.StatusCode.Should().Be(HttpStatusCode.ServiceUnavailable);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        doc.RootElement.GetProperty("detail").GetString()
            .Should().Be("The AI service is unavailable. Please try again later.");
    }
}
