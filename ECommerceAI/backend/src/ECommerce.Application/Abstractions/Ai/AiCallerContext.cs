namespace ECommerce.Application.Abstractions.Ai;

/// <summary>
/// Verified caller identity for outbound AI-service calls.
/// Built only from ASP.NET Core's validated JWT (or a service principal for anonymous health).
/// Never accept user id / roles from the browser request body.
/// </summary>
public sealed record AiCallerContext(
    Guid? UserId,
    string? Email,
    IReadOnlyList<string> Roles,
    string CorrelationId,
    bool IsServiceCall = false);
