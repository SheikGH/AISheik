namespace ECommerce.Infrastructure.Ai;

/// <summary>
/// Named scheme / policy for inbound internal AI JWTs (Python → ASP.NET).
/// </summary>
public static class InternalAiAuthDefaults
{
    public const string AuthenticationScheme = "InternalAiJwt";

    public const string UserPolicy = "InternalAiUser";
}
