using System.Text;
using ECommerce.Application.Abstractions.Ai;

namespace ECommerce.API.IntegrationTests.Infrastructure;

/// <summary>
/// Test double for the Python AI service. Records the last caller context
/// so tests can assert verified identity was used for the outbound call.
/// </summary>
public sealed class FakeAiServiceClient : IAiServiceClient
{
    public AiCallerContext? LastCaller { get; set; }

    public string? LastPath { get; set; }

    public int ChatCallCount { get; private set; }

    public int FeedbackCallCount { get; private set; }

    public int ApprovalDecisionCallCount { get; private set; }

    /// <summary>When set, chat JSON includes this langsmith_run_id.</summary>
    public string? ChatLangsmithRunId { get; set; }

    public string ChatConversationId { get; set; } = "test-conv";

    public void ResetCounters()
    {
        ChatCallCount = 0;
        FeedbackCallCount = 0;
        ApprovalDecisionCallCount = 0;
        LastCaller = null;
        LastPath = null;
    }

    public Task<AiProxyResult> SendAsync(
        string method,
        string relativePath,
        Stream? requestBody,
        string? contentType,
        IReadOnlyDictionary<string, string>? query,
        AiCallerContext caller,
        CancellationToken cancellationToken)
    {
        LastCaller = caller;
        LastPath = relativePath;

        if (relativePath.Contains("/chat", StringComparison.OrdinalIgnoreCase))
        {
            ChatCallCount++;
            var runJson = ChatLangsmithRunId is null
                ? "null"
                : $"\"{ChatLangsmithRunId}\"";
            var json = $$"""
                {
                  "conversation_id": "{{ChatConversationId}}",
                  "user_message": "Hello",
                  "assistant_message": "Hi from fake AI",
                  "model": "llama3.2:3b",
                  "response_time": 0.1,
                  "sources": [],
                  "found": null,
                  "langsmith_run_id": {{runJson}}
                }
                """;
            return Task.FromResult(new AiProxyResult(200, "application/json", Encoding.UTF8.GetBytes(json)));
        }

        if (relativePath.Contains("/approvals/decision", StringComparison.OrdinalIgnoreCase))
        {
            ApprovalDecisionCallCount++;
            var json = """
                {
                  "conversation_id": "test-conv",
                  "approval_id": "appr-1",
                  "approved": true,
                  "status": "approved_simulated",
                  "assistant_message": "[SIMULATED] Action approved. No live store data was changed.",
                  "simulated": true
                }
                """;
            return Task.FromResult(new AiProxyResult(200, "application/json", Encoding.UTF8.GetBytes(json)));
        }

        if (relativePath.Contains("/feedback", StringComparison.OrdinalIgnoreCase))
        {
            FeedbackCallCount++;
            var json = """{"accepted":true,"key":"user_thumb","detail":null}""";
            return Task.FromResult(new AiProxyResult(200, "application/json", Encoding.UTF8.GetBytes(json)));
        }

        if (relativePath.Contains("/health", StringComparison.OrdinalIgnoreCase))
        {
            var json = """{"status":"ok","ollama_status":"connected","model":"llama3.2:3b"}""";
            return Task.FromResult(new AiProxyResult(200, "application/json", Encoding.UTF8.GetBytes(json)));
        }

        if (relativePath.Contains("/ask", StringComparison.OrdinalIgnoreCase))
        {
            var json = """{"answer":"FAQ answer","found":true,"sources":[]}""";
            return Task.FromResult(new AiProxyResult(200, "application/json", Encoding.UTF8.GetBytes(json)));
        }

        var empty = Encoding.UTF8.GetBytes("""{"ok":true}""");
        return Task.FromResult(new AiProxyResult(200, "application/json", empty));
    }
}
