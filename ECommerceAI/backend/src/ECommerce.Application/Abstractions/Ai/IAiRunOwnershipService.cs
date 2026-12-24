namespace ECommerce.Application.Abstractions.Ai;

public interface IAiRunOwnershipService
{
    /// <summary>
    /// Idempotently records that <paramref name="userId"/> owns <paramref name="runId"/>.
    /// Never reassigns an existing run to a different user.
    /// </summary>
    Task<AiRunOwnershipRegistrationResult> TryRegisterAsync(
        Guid userId,
        string runId,
        string? conversationId,
        CancellationToken cancellationToken);

    Task<AiRunOwnershipLookupResult> LookupAsync(
        string runId,
        CancellationToken cancellationToken);
}
