namespace ECommerce.API.RateLimiting;

/// <summary>
/// Named ASP.NET rate-limit policies for browser-facing AI / knowledge BFF routes.
/// </summary>
public static class AiRateLimitPolicies
{
    public const string Health = "ai-health";
    public const string Chat = "ai-chat";
    public const string Feedback = "ai-feedback";
    public const string Models = "ai-models";
    public const string KnowledgeAsk = "knowledge-ask";
    public const string KnowledgeAdminRead = "knowledge-admin-read";
    public const string KnowledgeAdminMutation = "knowledge-admin-mutation";

    /// <summary>Internal AI → ASP.NET order lookups (partitioned by JWT subject).</summary>
    public const string InternalOrders = "ai-internal-orders";
}
