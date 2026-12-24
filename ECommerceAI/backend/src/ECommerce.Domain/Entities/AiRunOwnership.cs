namespace ECommerce.Domain.Entities;

/// <summary>
/// Maps a LangSmith root run id to the verified ASP.NET user who produced the chat turn.
/// Used to authorize thumbs feedback without trusting Angular-supplied user ids.
/// </summary>
public class AiRunOwnership
{
    public int Id { get; set; }

    public string RunId { get; set; } = string.Empty;

    public Guid UserId { get; set; }

    public string? ConversationId { get; set; }

    public DateTime CreatedAtUtc { get; set; }
}
