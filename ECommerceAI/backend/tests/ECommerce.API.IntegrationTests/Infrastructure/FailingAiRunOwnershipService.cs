using ECommerce.Application.Abstractions.Ai;

namespace ECommerce.API.IntegrationTests.Infrastructure;

/// <summary>
/// Forces ownership persistence/lookup failures for fail-open chat / fail-closed feedback tests.
/// </summary>
public sealed class FailingAiRunOwnershipService : IAiRunOwnershipService
{
    public bool FailRegister { get; set; }

    public bool FailLookup { get; set; }

    public Task<AiRunOwnershipRegistrationResult> TryRegisterAsync(
        Guid userId,
        string runId,
        string? conversationId,
        CancellationToken cancellationToken)
    {
        if (FailRegister)
            return Task.FromResult(AiRunOwnershipRegistrationResult.PersistenceFailed);

        return Task.FromResult(AiRunOwnershipRegistrationResult.Registered);
    }

    public Task<AiRunOwnershipLookupResult> LookupAsync(
        string runId,
        CancellationToken cancellationToken)
    {
        if (FailLookup)
        {
            return Task.FromResult(new AiRunOwnershipLookupResult(
                AiRunOwnershipLookupStatus.DatabaseUnavailable,
                null));
        }

        return Task.FromResult(new AiRunOwnershipLookupResult(
            AiRunOwnershipLookupStatus.NotFound,
            null));
    }
}
