using System.Text;
using System.Text.Json;

namespace ECommerce.API.Extensions;

/// <summary>
/// Reads snake_case fields from trusted Python AI JSON without changing the public contract.
/// </summary>
public static class AiRunOwnershipResponseParser
{
    public static bool TryReadChatOwnershipFields(
        byte[] body,
        out string? langsmithRunId,
        out string? conversationId)
    {
        langsmithRunId = null;
        conversationId = null;

        if (body.Length == 0)
            return false;

        try
        {
            using var document = JsonDocument.Parse(body);
            var root = document.RootElement;

            if (root.TryGetProperty("langsmith_run_id", out var runElement)
                && runElement.ValueKind == JsonValueKind.String)
            {
                langsmithRunId = runElement.GetString();
            }

            if (root.TryGetProperty("conversation_id", out var conversationElement)
                && conversationElement.ValueKind == JsonValueKind.String)
            {
                conversationId = conversationElement.GetString();
            }

            return !string.IsNullOrWhiteSpace(langsmithRunId);
        }
        catch (JsonException)
        {
            return false;
        }
    }

    public static bool TryReadFeedbackRunId(byte[] body, out string? runId)
    {
        runId = null;

        if (body.Length == 0)
            return false;

        try
        {
            using var document = JsonDocument.Parse(Encoding.UTF8.GetString(body), new JsonDocumentOptions
            {
                AllowTrailingCommas = true
            });

            if (!document.RootElement.TryGetProperty("run_id", out var runElement))
                return false;

            if (runElement.ValueKind != JsonValueKind.String)
                return false;

            runId = runElement.GetString();
            return !string.IsNullOrWhiteSpace(runId);
        }
        catch (JsonException)
        {
            return false;
        }
    }
}
