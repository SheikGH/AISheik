using System.Security.Claims;
using System.Threading.RateLimiting;
using ECommerce.API.Extensions;
using Microsoft.AspNetCore.RateLimiting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace ECommerce.API.RateLimiting;

public static class AiRateLimitingExtensions
{
    public static IServiceCollection AddAiRateLimiting(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        services.Configure<AiRateLimitingOptions>(configuration.GetSection(AiRateLimitingOptions.SectionName));
        services.Configure<AuthRateLimitingOptions>(configuration.GetSection(AuthRateLimitingOptions.SectionName));

        services.AddRateLimiter(options =>
        {
            options.RejectionStatusCode = StatusCodes.Status429TooManyRequests;
            options.OnRejected = async (context, cancellationToken) =>
            {
                var rateLogger = context.HttpContext.RequestServices
                    .GetRequiredService<ILoggerFactory>()
                    .CreateLogger("ECommerce.API.RateLimiting");
                rateLogger.LogWarning(
                    "Rate limit exceeded | category=rate_limit correlation={CorrelationId}",
                    context.HttpContext.TraceIdentifier);

                if (context.Lease.TryGetMetadata(MetadataName.RetryAfter, out var retryAfter))
                {
                    context.HttpContext.Response.Headers.RetryAfter =
                        ((int)Math.Ceiling(retryAfter.TotalSeconds)).ToString();
                }

                context.HttpContext.Response.ContentType = "application/problem+json";
                await context.HttpContext.Response.WriteAsJsonAsync(
                    new
                    {
                        type = "https://httpstatuses.com/429",
                        title = "Too Many Requests",
                        status = StatusCodes.Status429TooManyRequests,
                        detail = "Rate limit exceeded. Please retry later.",
                        instance = context.HttpContext.Request.Path.Value,
                        traceId = context.HttpContext.TraceIdentifier
                    },
                    cancellationToken);
            };

            options.AddPolicy(AiRateLimitPolicies.Health, httpContext =>
            {
                var opts = httpContext.RequestServices
                    .GetRequiredService<IOptionsMonitor<AiRateLimitingOptions>>()
                    .CurrentValue;
                var windowSeconds = opts.WindowSeconds <= 0 ? 60 : opts.WindowSeconds;
                return CreateFixedWindowIpPartition(
                    httpContext,
                    windowSeconds,
                    opts.HealthPermitLimit);
            });

            options.AddPolicy(AiRateLimitPolicies.Chat, httpContext =>
                CreateAuthenticatedPartition(httpContext, static opts => opts.ChatPermitLimit));

            options.AddPolicy(AiRateLimitPolicies.Feedback, httpContext =>
                CreateAuthenticatedPartition(httpContext, static opts => opts.FeedbackPermitLimit));

            options.AddPolicy(AiRateLimitPolicies.Models, httpContext =>
                CreateAuthenticatedPartition(httpContext, static opts => opts.ModelsPermitLimit));

            options.AddPolicy(AiRateLimitPolicies.KnowledgeAsk, httpContext =>
                CreateAuthenticatedPartition(httpContext, static opts => opts.KnowledgeAskPermitLimit));

            options.AddPolicy(AiRateLimitPolicies.KnowledgeAdminRead, httpContext =>
                CreateAuthenticatedPartition(httpContext, static opts => opts.KnowledgeAdminReadPermitLimit));

            options.AddPolicy(AiRateLimitPolicies.KnowledgeAdminMutation, httpContext =>
                CreateAuthenticatedPartition(httpContext, static opts => opts.KnowledgeAdminMutationPermitLimit));

            options.AddPolicy(AiRateLimitPolicies.InternalOrders, httpContext =>
                CreateAuthenticatedPartition(httpContext, static opts => opts.InternalOrdersPermitLimit));

            options.AddPolicy(AuthRateLimitPolicies.Login, httpContext =>
                CreateAuthIpPartition(httpContext, static opts => opts.LoginPermitLimit));

            options.AddPolicy(AuthRateLimitPolicies.Register, httpContext =>
                CreateAuthIpPartition(httpContext, static opts => opts.RegisterPermitLimit));
        });

        return services;
    }

    private static RateLimitPartition<string> CreateAuthIpPartition(
        HttpContext httpContext,
        Func<AuthRateLimitingOptions, int> permitSelector)
    {
        var options = httpContext.RequestServices
            .GetRequiredService<IOptionsMonitor<AuthRateLimitingOptions>>()
            .CurrentValue;

        var windowSeconds = options.WindowSeconds <= 0 ? 60 : options.WindowSeconds;
        return CreateFixedWindowIpPartition(httpContext, windowSeconds, permitSelector(options));
    }

    private static RateLimitPartition<string> CreateFixedWindowIpPartition(
        HttpContext httpContext,
        int windowSeconds,
        int permitLimit)
    {
        var partitionKey = ResolveClientIpPartitionKey(httpContext);
        var permits = Math.Max(1, permitLimit);
        var window = windowSeconds <= 0 ? 60 : windowSeconds;

        return RateLimitPartition.GetFixedWindowLimiter(
            partitionKey,
            _ => new FixedWindowRateLimiterOptions
            {
                PermitLimit = permits,
                Window = TimeSpan.FromSeconds(window),
                QueueLimit = 0,
                AutoReplenishment = true
            });
    }

    /// <summary>
    /// Partition anonymous auth by remote IP. Never trusts email/body for the bucket key.
    /// </summary>
    private static string ResolveClientIpPartitionKey(HttpContext httpContext)
    {
        var ip = httpContext.Connection.RemoteIpAddress?.ToString();
        if (!string.IsNullOrWhiteSpace(ip))
            return $"ip:{ip}";

        return $"ip-missing:{httpContext.Connection.Id}";
    }

    private static RateLimitPartition<string> CreateAuthenticatedPartition(
        HttpContext httpContext,
        Func<AiRateLimitingOptions, int> permitSelector)
    {
        var options = httpContext.RequestServices
            .GetRequiredService<IOptionsMonitor<AiRateLimitingOptions>>()
            .CurrentValue;

        var windowSeconds = options.WindowSeconds <= 0 ? 60 : options.WindowSeconds;
        var permitLimit = Math.Max(1, permitSelector(options));
        var partitionKey = ResolveAuthenticatedPartitionKey(httpContext);

        return RateLimitPartition.GetFixedWindowLimiter(
            partitionKey,
            _ => new FixedWindowRateLimiterOptions
            {
                PermitLimit = permitLimit,
                Window = TimeSpan.FromSeconds(windowSeconds),
                QueueLimit = 0,
                AutoReplenishment = true
            });
    }

    /// <summary>
    /// Partition by verified JWT subject only. Never trusts body/headers for user id.
    /// Does not fall back to client IP for authenticated policies.
    /// </summary>
    private static string ResolveAuthenticatedPartitionKey(HttpContext httpContext)
    {
        if (CurrentUser.TryGetUserId(httpContext.User, out var userId))
            return $"user:{userId:D}";

        var subject = httpContext.User.FindFirstValue(ClaimTypes.NameIdentifier)
            ?? httpContext.User.FindFirstValue("sub");

        if (!string.IsNullOrWhiteSpace(subject))
            return $"sub:{subject}";

        // Auth-required endpoint without a verified subject: isolate by connection, never share an IP bucket.
        return $"missing-subject:{httpContext.Connection.Id}";
    }
}
