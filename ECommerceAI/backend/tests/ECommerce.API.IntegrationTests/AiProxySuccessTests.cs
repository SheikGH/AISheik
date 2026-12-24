using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Constants;
using ECommerce.Infrastructure.Identity;
using ECommerce.Infrastructure.Persistence;
using FluentAssertions;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace ECommerce.API.IntegrationTests;

[Collection(AiProxyFakeCollection.Name)]
public class AiProxySuccessTests : IAsyncLifetime
{
    private readonly AiProxyWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public AiProxySuccessTests(AiProxyWebApplicationFactory factory)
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
        _factory.FakeAi.ResetCounters();
        _factory.FakeAi.ChatLangsmithRunId = null;
    }

    public Task DisposeAsync() => Task.CompletedTask;

    [Fact]
    public async Task Authenticated_chat_succeeds_and_forwards_verified_user()
    {
        var user = await RegisterAsync();

        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "Hello" },
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        doc.RootElement.GetProperty("assistant_message").GetString().Should().Be("Hi from fake AI");

        _factory.FakeAi.LastPath.Should().Contain("/api/ai/chat");
        _factory.FakeAi.LastCaller.Should().NotBeNull();
        _factory.FakeAi.LastCaller!.UserId.Should().Be(user.UserId);
        _factory.FakeAi.LastCaller.Roles.Should().Contain(AppRoles.User);
        _factory.FakeAi.LastCaller.IsServiceCall.Should().BeFalse();
    }

    [Fact]
    public async Task Authenticated_approval_decision_proxies_to_ai_service()
    {
        var user = await RegisterAsync();

        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/approvals/decision",
            new
            {
                conversation_id = "test-conv",
                approval_id = "appr-1",
                approved = true,
                reviewer_note = "ok"
            },
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        doc.RootElement.GetProperty("simulated").GetBoolean().Should().BeTrue();
        doc.RootElement.GetProperty("status").GetString().Should().Be("approved_simulated");

        _factory.FakeAi.LastPath.Should().Contain("/api/ai/approvals/decision");
        _factory.FakeAi.ApprovalDecisionCallCount.Should().Be(1);
        _factory.FakeAi.LastCaller.Should().NotBeNull();
        _factory.FakeAi.LastCaller!.UserId.Should().Be(user.UserId);
        _factory.FakeAi.LastCaller.IsServiceCall.Should().BeFalse();
    }

    [Fact]
    public async Task Authenticated_knowledge_ask_succeeds()
    {
        var user = await RegisterAsync();

        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/knowledge/ask",
            new { question = "How long is shipping?" },
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        _factory.FakeAi.LastPath.Should().Contain("/api/knowledge/ask");
        _factory.FakeAi.LastCaller!.UserId.Should().Be(user.UserId);
    }

    [Fact]
    public async Task Knowledge_ask_without_jwt_returns_401()
    {
        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/knowledge/ask",
            new { question = "How long?" }));

        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task Anonymous_health_uses_service_caller()
    {
        var response = await _client.SendAsync(ApiTestBase.Request(HttpMethod.Get, "/api/ai/health"));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        _factory.FakeAi.LastCaller.Should().NotBeNull();
        _factory.FakeAi.LastCaller!.IsServiceCall.Should().BeTrue();
    }

    [Fact]
    public async Task Commerce_products_still_work_without_ai()
    {
        var response = await _client.SendAsync(ApiTestBase.Request(HttpMethod.Get, "/api/products"));
        response.StatusCode.Should().Be(HttpStatusCode.OK);
    }

    private async Task<AuthResponseDto> RegisterAsync()
    {
        var email = $"ai_user_{Guid.NewGuid():N}@example.com";
        var response = await _client.SendAsync(ApiTestBase.Request(HttpMethod.Post, "/api/auth/register", new
        {
            email,
            password = "Password1",
            fullName = "AI User"
        }));
        response.EnsureSuccessStatusCode();
        return await ApiTestBase.ReadAsync<AuthResponseDto>(response);
    }
}
