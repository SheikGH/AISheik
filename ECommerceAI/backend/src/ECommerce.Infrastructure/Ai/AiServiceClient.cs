using System.Diagnostics;
using System.Net.Http.Headers;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Domain.Exceptions;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace ECommerce.Infrastructure.Ai;

public sealed class AiServiceClient : IAiServiceClient
{
    private readonly HttpClient _httpClient;
    private readonly IInternalAiTokenService _tokenService;
    private readonly ILogger<AiServiceClient> _logger;

    public AiServiceClient(
        HttpClient httpClient,
        IInternalAiTokenService tokenService,
        IOptions<AiServiceOptions> options,
        ILogger<AiServiceClient> logger)
    {
        _httpClient = httpClient;
        _tokenService = tokenService;
        _logger = logger;

        var settings = options.Value;
        if (string.IsNullOrWhiteSpace(settings.BaseUrl))
            throw new InvalidOperationException("AiService:BaseUrl is required.");

        _httpClient.BaseAddress = new Uri(settings.BaseUrl.TrimEnd('/') + "/");
        _httpClient.Timeout = TimeSpan.FromSeconds(settings.TimeoutSeconds <= 0 ? 120 : settings.TimeoutSeconds);
    }

    public async Task<AiProxyResult> SendAsync(
        string method,
        string relativePath,
        Stream? requestBody,
        string? contentType,
        IReadOnlyDictionary<string, string>? query,
        AiCallerContext caller,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(method);
        ArgumentException.ThrowIfNullOrWhiteSpace(relativePath);

        var path = relativePath.TrimStart('/');
        if (query is { Count: > 0 })
        {
            var pairs = query
                .Where(static pair => !string.IsNullOrWhiteSpace(pair.Key))
                .Select(pair => $"{Uri.EscapeDataString(pair.Key)}={Uri.EscapeDataString(pair.Value)}");
            path += "?" + string.Join("&", pairs);
        }

        using var request = new HttpRequestMessage(new HttpMethod(method), path);
        var internalToken = _tokenService.CreateToken(caller);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", internalToken);
        request.Headers.TryAddWithoutValidation("X-Correlation-Id", caller.CorrelationId);

        if (requestBody is not null)
        {
            request.Content = new StreamContent(requestBody);
            if (!string.IsNullOrWhiteSpace(contentType))
                request.Content.Headers.ContentType = MediaTypeHeaderValue.Parse(contentType);
        }

        var pathWithoutQuery = path.Split('?', 2)[0];
        _logger.LogInformation(
            "AI proxy {Method} {Path} correlation={CorrelationId} serviceCall={IsServiceCall} userPresent={UserPresent}",
            method,
            pathWithoutQuery,
            caller.CorrelationId,
            caller.IsServiceCall,
            caller.UserId.HasValue);

        var stopwatch = Stopwatch.StartNew();
        HttpResponseMessage response;
        try
        {
            response = await _httpClient.SendAsync(
                request,
                HttpCompletionOption.ResponseHeadersRead,
                cancellationToken);
        }
        catch (TaskCanceledException exception) when (!cancellationToken.IsCancellationRequested)
        {
            stopwatch.Stop();
            _logger.LogWarning(
                exception,
                "AI service timed out | category=upstream_timeout correlation={CorrelationId} durationMs={DurationMs}",
                caller.CorrelationId,
                stopwatch.ElapsedMilliseconds);
            throw new ServiceUnavailableException("The AI service timed out. Please try again.");
        }
        catch (HttpRequestException exception)
        {
            stopwatch.Stop();
            _logger.LogWarning(
                exception,
                "AI service unreachable | category=upstream_unavailable correlation={CorrelationId} durationMs={DurationMs}",
                caller.CorrelationId,
                stopwatch.ElapsedMilliseconds);
            throw new ServiceUnavailableException("The AI service is unavailable. Please try again later.");
        }

        using (response)
        {
            var body = await response.Content.ReadAsByteArrayAsync(cancellationToken);
            var responseContentType = response.Content.Headers.ContentType?.ToString();
            stopwatch.Stop();

            if ((int)response.StatusCode >= 500)
            {
                _logger.LogWarning(
                    "AI service returned {StatusCode} | correlation={CorrelationId} durationMs={DurationMs}",
                    (int)response.StatusCode,
                    caller.CorrelationId,
                    stopwatch.ElapsedMilliseconds);
            }
            else
            {
                _logger.LogInformation(
                    "AI proxy completed {Method} {Path} status={StatusCode} correlation={CorrelationId} durationMs={DurationMs}",
                    method,
                    pathWithoutQuery,
                    (int)response.StatusCode,
                    caller.CorrelationId,
                    stopwatch.ElapsedMilliseconds);
            }

            return new AiProxyResult((int)response.StatusCode, responseContentType, body);
        }
    }
}
