namespace ECommerce.Infrastructure.Ai;

/// <summary>
/// Dedicated JWT settings for service-to-service AI calls.
/// Must not reuse the browser Jwt:Key unless explicitly justified.
/// </summary>
public sealed class InternalAiJwtSettings
{
    public const string SectionName = "InternalAiJwt";

    public string Issuer { get; set; } = "ECommerceAI.Backend";

    public string Audience { get; set; } = "ECommerceAI.AiService";

    public string Key { get; set; } = string.Empty;

    /// <summary>Short lifetime reduces replay risk for internal tokens.</summary>
    public int ExpiryMinutes { get; set; } = 5;
}
