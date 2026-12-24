namespace ECommerce.API.RateLimiting;

/// <summary>
/// Tunable fixed-window limits for anonymous auth routes (login / register).
/// Bound from configuration section <c>AuthRateLimiting</c>.
/// Partitioned by client IP (not email/body).
/// </summary>
public sealed class AuthRateLimitingOptions
{
    public const string SectionName = "AuthRateLimiting";

    /// <summary>Fixed window length in seconds (default 60).</summary>
    public int WindowSeconds { get; set; } = 60;

    /// <summary>Max login attempts per IP per window.</summary>
    public int LoginPermitLimit { get; set; } = 10;

    /// <summary>Max register attempts per IP per window.</summary>
    public int RegisterPermitLimit { get; set; } = 5;
}
