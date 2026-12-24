namespace ECommerce.Application.Abstractions.Ai;

/// <summary>
/// Raw proxied response from the Python AI service (preserves snake_case JSON contracts).
/// </summary>
public sealed record AiProxyResult(
    int StatusCode,
    string? ContentType,
    byte[] Body);
