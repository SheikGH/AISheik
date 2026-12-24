using System.Net;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Domain.Exceptions;
using ECommerce.Infrastructure.Ai;
using FluentAssertions;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;

namespace ECommerce.API.IntegrationTests;

/// <summary>
/// Phase 10 Unit 7B — real <see cref="AiServiceClient"/> maps upstream failures to safe 503 messages.
/// No live Python AI process required (handler throws).
/// </summary>
public class AiServiceClientFailureTests
{
    [Fact]
    public async Task SendAsync_maps_HttpRequestException_to_unavailable_message()
    {
        var client = CreateClient(new ThrowingHandler(new HttpRequestException("Connection refused")));

        var act = () => client.SendAsync(
            "GET",
            "/api/ai/health",
            requestBody: null,
            contentType: null,
            query: null,
            caller: ServiceCaller(),
            cancellationToken: CancellationToken.None);

        var error = await act.Should().ThrowAsync<ServiceUnavailableException>();
        error.Which.Message.Should().Be("The AI service is unavailable. Please try again later.");
    }

    [Fact]
    public async Task SendAsync_maps_timeout_TaskCanceledException_to_timeout_message()
    {
        var client = CreateClient(new ThrowingHandler(new TaskCanceledException("timed out")));

        var act = () => client.SendAsync(
            "POST",
            "/api/ai/chat",
            requestBody: null,
            contentType: null,
            query: null,
            caller: ServiceCaller(),
            cancellationToken: CancellationToken.None);

        var error = await act.Should().ThrowAsync<ServiceUnavailableException>();
        error.Which.Message.Should().Be("The AI service timed out. Please try again.");
    }

    [Fact]
    public async Task SendAsync_does_not_rewrite_caller_cancellation()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var client = CreateClient(new CancelAwareHandler());

        var act = () => client.SendAsync(
            "GET",
            "/api/ai/health",
            requestBody: null,
            contentType: null,
            query: null,
            caller: ServiceCaller(),
            cancellationToken: cts.Token);

        // Caller cancel must surface as cancellation, not "AI timed out" 503 mapping.
        await act.Should().ThrowAsync<OperationCanceledException>();
    }

    private static AiServiceClient CreateClient(HttpMessageHandler handler)
    {
        var http = new HttpClient(handler)
        {
            BaseAddress = new Uri("http://127.0.0.1:9/")
        };
        var options = Options.Create(new AiServiceOptions
        {
            BaseUrl = "http://127.0.0.1:9",
            TimeoutSeconds = 5
        });
        return new AiServiceClient(
            http,
            new StubTokenService(),
            options,
            NullLogger<AiServiceClient>.Instance);
    }

    private static AiCallerContext ServiceCaller() =>
        new(
            UserId: null,
            Email: null,
            Roles: ["Service"],
            CorrelationId: "corr-unit7b",
            IsServiceCall: true);

    private sealed class StubTokenService : IInternalAiTokenService
    {
        public string CreateToken(AiCallerContext caller) => "test-internal-token";
    }

    private sealed class ThrowingHandler : HttpMessageHandler
    {
        private readonly Exception _error;

        public ThrowingHandler(Exception error) => _error = error;

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromException<HttpResponseMessage>(_error);
    }

    private sealed class CancelAwareHandler : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromCanceled<HttpResponseMessage>(cancellationToken);
    }
}
