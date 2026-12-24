namespace ECommerce.API.RateLimiting;

/// <summary>
/// Tunable fixed-window limits for AI / knowledge BFF routes.
/// Bound from configuration section <c>AiRateLimiting</c>.
/// </summary>
public sealed class AiRateLimitingOptions
{
    public const string SectionName = "AiRateLimiting";

    /// <summary>Sliding window length in seconds (default 60).</summary>
    public int WindowSeconds { get; set; } = 60;

    /// <summary>
    /// Soft IP budget for anonymous <c>GET /api/ai/health</c> (status pill).
    /// High by default so normal UI checks are unaffected.
    /// </summary>
    public int HealthPermitLimit { get; set; } = 60;

    public int ChatPermitLimit { get; set; } = 10;

    public int KnowledgeAskPermitLimit { get; set; } = 15;

    public int FeedbackPermitLimit { get; set; } = 20;

    public int ModelsPermitLimit { get; set; } = 30;

    /// <summary>Admin reads: status / documents.</summary>
    public int KnowledgeAdminReadPermitLimit { get; set; } = 30;

    /// <summary>Admin mutations: ingest / delete.</summary>
    public int KnowledgeAdminMutationPermitLimit { get; set; } = 5;

    /// <summary>
    /// Budget for <c>/api/ai-internal/orders*</c> (Python order tools).
    /// Higher than chat because one chat turn may call several tools.
    /// </summary>
    public int InternalOrdersPermitLimit { get; set; } = 30;
}
