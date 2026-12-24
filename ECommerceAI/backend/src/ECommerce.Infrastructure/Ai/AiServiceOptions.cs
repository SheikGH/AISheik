namespace ECommerce.Infrastructure.Ai;

public sealed class AiServiceOptions
{
    public const string SectionName = "AiService";

    /// <summary>Base URL of the Python FastAPI service, e.g. http://127.0.0.1:8001</summary>
    public string BaseUrl { get; set; } = "http://127.0.0.1:8001";

    /// <summary>Outbound HTTP timeout in seconds (covers Ollama-backed chat).</summary>
    public int TimeoutSeconds { get; set; } = 120;
}
