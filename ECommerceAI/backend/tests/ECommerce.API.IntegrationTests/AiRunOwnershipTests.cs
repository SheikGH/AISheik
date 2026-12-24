using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Entities;
using ECommerce.Infrastructure.Identity;
using ECommerce.Infrastructure.Persistence;
using FluentAssertions;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace ECommerce.API.IntegrationTests;

[Collection(AiProxyFakeCollection.Name)]
public class AiRunOwnershipTests : IAsyncLifetime
{
    private readonly AiProxyWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public AiRunOwnershipTests(AiProxyWebApplicationFactory factory)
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
        _factory.FakeAi.ChatConversationId = "test-conv";
    }

    public Task DisposeAsync() => Task.CompletedTask;

    [Fact]
    public async Task Chat_with_run_id_persists_ownership_for_jwt_user()
    {
        var user = await RegisterAsync();
        var runId = $"run-{Guid.NewGuid():N}";
        _factory.FakeAi.ChatLangsmithRunId = runId;
        _factory.FakeAi.ChatConversationId = "conv-owner-1";

        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "Hello" },
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        doc.RootElement.GetProperty("langsmith_run_id").GetString().Should().Be(runId);

        var row = await FindOwnershipAsync(runId);
        row.Should().NotBeNull();
        row!.UserId.Should().Be(user.UserId);
        row.ConversationId.Should().Be("conv-owner-1");
        row.RunId.Should().Be(runId);
    }

    [Fact]
    public async Task Chat_with_null_run_id_succeeds_without_ownership_row()
    {
        var user = await RegisterAsync();
        _factory.FakeAi.ChatLangsmithRunId = null;

        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "Hello" },
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        (await CountOwnershipAsync()).Should().Be(0);
    }

    [Fact]
    public async Task Duplicate_same_owner_registration_is_idempotent()
    {
        var user = await RegisterAsync();
        var runId = $"run-{Guid.NewGuid():N}";
        _factory.FakeAi.ChatLangsmithRunId = runId;

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post, "/api/ai/chat", new { message = "1" }, user.Token)))
            .StatusCode.Should().Be(HttpStatusCode.OK);

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post, "/api/ai/chat", new { message = "2" }, user.Token)))
            .StatusCode.Should().Be(HttpStatusCode.OK);

        (await CountOwnershipAsync(runId)).Should().Be(1);
    }

    [Fact]
    public async Task Different_owner_cannot_overwrite_existing_run()
    {
        var userA = await RegisterAsync();
        var userB = await RegisterAsync();
        var runId = $"run-{Guid.NewGuid():N}";
        _factory.FakeAi.ChatLangsmithRunId = runId;

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post, "/api/ai/chat", new { message = "a" }, userA.Token)))
            .StatusCode.Should().Be(HttpStatusCode.OK);

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post, "/api/ai/chat", new { message = "b" }, userB.Token)))
            .StatusCode.Should().Be(HttpStatusCode.OK);

        var row = await FindOwnershipAsync(runId);
        row.Should().NotBeNull();
        row!.UserId.Should().Be(userA.UserId);
        (await CountOwnershipAsync(runId)).Should().Be(1);
    }

    [Fact]
    public async Task Owner_can_submit_feedback_and_python_is_called()
    {
        var user = await RegisterAsync();
        var runId = $"run-{Guid.NewGuid():N}";
        _factory.FakeAi.ChatLangsmithRunId = runId;

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post, "/api/ai/chat", new { message = "Hello" }, user.Token)))
            .EnsureSuccessStatusCode();

        var feedback = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/feedback",
            new { run_id = runId, rating = "up" },
            user.Token));

        feedback.StatusCode.Should().Be(HttpStatusCode.OK);
        _factory.FakeAi.FeedbackCallCount.Should().Be(1);
        _factory.FakeAi.LastPath.Should().Contain("/api/ai/feedback");
    }

    [Fact]
    public async Task Other_user_gets_403_and_feedback_is_not_forwarded()
    {
        var userA = await RegisterAsync();
        var userB = await RegisterAsync();
        var runId = $"run-{Guid.NewGuid():N}";
        _factory.FakeAi.ChatLangsmithRunId = runId;

        (await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post, "/api/ai/chat", new { message = "Hello" }, userA.Token)))
            .EnsureSuccessStatusCode();

        var feedback = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/feedback",
            new { run_id = runId, rating = "down" },
            userB.Token));

        feedback.StatusCode.Should().Be(HttpStatusCode.Forbidden);
        _factory.FakeAi.FeedbackCallCount.Should().Be(0);
    }

    [Fact]
    public async Task Unknown_run_id_is_rejected_without_forwarding()
    {
        var user = await RegisterAsync();

        var feedback = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/feedback",
            new { run_id = $"missing-{Guid.NewGuid():N}", rating = "up" },
            user.Token));

        feedback.StatusCode.Should().Be(HttpStatusCode.NotFound);
        _factory.FakeAi.FeedbackCallCount.Should().Be(0);
    }

    [Fact]
    public async Task Missing_run_id_returns_400_without_forwarding()
    {
        var user = await RegisterAsync();

        var feedback = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/feedback",
            new { rating = "up" },
            user.Token));

        feedback.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        _factory.FakeAi.FeedbackCallCount.Should().Be(0);
    }

    private async Task<AuthResponseDto> RegisterAsync()
    {
        var email = $"own_{Guid.NewGuid():N}@example.com";
        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/register",
            new { email, password = "Password1", fullName = "Owner User" }));
        response.EnsureSuccessStatusCode();
        return await ApiTestBase.ReadAsync<AuthResponseDto>(response);
    }

    private async Task<AiRunOwnership?> FindOwnershipAsync(string runId)
    {
        await using var scope = _factory.Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<ECommerceDbContext>();
        return await db.AiRunOwnerships.AsNoTracking().FirstOrDefaultAsync(row => row.RunId == runId);
    }

    private async Task<int> CountOwnershipAsync(string? runId = null)
    {
        await using var scope = _factory.Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<ECommerceDbContext>();
        if (runId is null)
            return await db.AiRunOwnerships.CountAsync();
        return await db.AiRunOwnerships.CountAsync(row => row.RunId == runId);
    }
}

[Collection(AiRunOwnershipFailureCollection.Name)]
public class AiRunOwnershipFailureTests : IAsyncLifetime
{
    private readonly AiRunOwnershipFailureWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public AiRunOwnershipFailureTests(AiRunOwnershipFailureWebApplicationFactory factory)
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
        _factory.FakeAi.ChatLangsmithRunId = $"run-{Guid.NewGuid():N}";
        _factory.FailingOwnership.FailRegister = false;
        _factory.FailingOwnership.FailLookup = false;
    }

    public Task DisposeAsync() => Task.CompletedTask;

    [Fact]
    public async Task Chat_still_succeeds_when_ownership_persistence_fails()
    {
        _factory.FailingOwnership.FailRegister = true;
        var user = await RegisterAsync();

        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/chat",
            new { message = "Hello" },
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        doc.RootElement.GetProperty("assistant_message").GetString().Should().Be("Hi from fake AI");
    }

    [Fact]
    public async Task Feedback_fails_closed_when_ownership_lookup_unavailable()
    {
        _factory.FailingOwnership.FailLookup = true;
        var user = await RegisterAsync();

        var feedback = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/ai/feedback",
            new { run_id = "any-run", rating = "up" },
            user.Token));

        feedback.StatusCode.Should().Be(HttpStatusCode.ServiceUnavailable);
        _factory.FakeAi.FeedbackCallCount.Should().Be(0);
    }

    private async Task<AuthResponseDto> RegisterAsync()
    {
        var email = $"fail_{Guid.NewGuid():N}@example.com";
        var response = await _client.SendAsync(ApiTestBase.Request(
            HttpMethod.Post,
            "/api/auth/register",
            new { email, password = "Password1", fullName = "Fail User" }));
        response.EnsureSuccessStatusCode();
        return await ApiTestBase.ReadAsync<AuthResponseDto>(response);
    }
}
