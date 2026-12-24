using ECommerce.Application.Abstractions;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Domain.Constants;
using ECommerce.Domain.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Logging;

namespace ECommerce.Infrastructure.Ai;

public sealed class AiRunOwnershipService : IAiRunOwnershipService
{
    private readonly IApplicationDbContext _db;
    private readonly ILogger<AiRunOwnershipService> _logger;

    public AiRunOwnershipService(IApplicationDbContext db, ILogger<AiRunOwnershipService> logger)
    {
        _db = db;
        _logger = logger;
    }

    public async Task<AiRunOwnershipRegistrationResult> TryRegisterAsync(
        Guid userId,
        string runId,
        string? conversationId,
        CancellationToken cancellationToken)
    {
        var cleanedRunId = NormalizeRunId(runId);
        if (cleanedRunId is null || userId == Guid.Empty)
            return AiRunOwnershipRegistrationResult.Skipped;

        var cleanedConversationId = NormalizeConversationId(conversationId);

        try
        {
            var existing = await _db.AiRunOwnerships
                .AsNoTracking()
                .FirstOrDefaultAsync(row => row.RunId == cleanedRunId, cancellationToken);

            if (existing is not null)
            {
                if (existing.UserId == userId)
                    return AiRunOwnershipRegistrationResult.AlreadyOwnedByCaller;

                _logger.LogWarning(
                    "AI run ownership conflict: run already owned by another user | runPresent={RunPresent}",
                    true);
                return AiRunOwnershipRegistrationResult.ConflictDifferentOwner;
            }

            _db.AiRunOwnerships.Add(new AiRunOwnership
            {
                RunId = cleanedRunId,
                UserId = userId,
                ConversationId = cleanedConversationId,
                CreatedAtUtc = DateTime.UtcNow
            });

            await _db.SaveChangesAsync(cancellationToken);
            return AiRunOwnershipRegistrationResult.Registered;
        }
        catch (DbUpdateException)
        {
            // Concurrent insert on unique RunId — re-check owner without reassigning.
            try
            {
                var raced = await _db.AiRunOwnerships
                    .AsNoTracking()
                    .FirstOrDefaultAsync(row => row.RunId == cleanedRunId, cancellationToken);

                if (raced is null)
                {
                    _logger.LogWarning("AI run ownership persistence failed after unique conflict | runPresent={RunPresent}", true);
                    return AiRunOwnershipRegistrationResult.PersistenceFailed;
                }

                return raced.UserId == userId
                    ? AiRunOwnershipRegistrationResult.AlreadyOwnedByCaller
                    : AiRunOwnershipRegistrationResult.ConflictDifferentOwner;
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "AI run ownership persistence failed during conflict resolution");
                return AiRunOwnershipRegistrationResult.PersistenceFailed;
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "AI run ownership persistence failed");
            return AiRunOwnershipRegistrationResult.PersistenceFailed;
        }
    }

    public async Task<AiRunOwnershipLookupResult> LookupAsync(
        string runId,
        CancellationToken cancellationToken)
    {
        var cleanedRunId = NormalizeRunId(runId);
        if (cleanedRunId is null)
            return new AiRunOwnershipLookupResult(AiRunOwnershipLookupStatus.NotFound, null);

        try
        {
            var owner = await _db.AiRunOwnerships
                .AsNoTracking()
                .Where(row => row.RunId == cleanedRunId)
                .Select(row => (Guid?)row.UserId)
                .FirstOrDefaultAsync(cancellationToken);

            return owner is Guid userId
                ? new AiRunOwnershipLookupResult(AiRunOwnershipLookupStatus.Found, userId)
                : new AiRunOwnershipLookupResult(AiRunOwnershipLookupStatus.NotFound, null);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "AI run ownership lookup failed (fail closed for feedback)");
            return new AiRunOwnershipLookupResult(AiRunOwnershipLookupStatus.DatabaseUnavailable, null);
        }
    }

    private static string? NormalizeRunId(string? runId)
    {
        var cleaned = (runId ?? string.Empty).Trim();
        if (cleaned.Length == 0 || cleaned.Length > FieldLengths.AiRunId)
            return null;
        return cleaned;
    }

    private static string? NormalizeConversationId(string? conversationId)
    {
        var cleaned = (conversationId ?? string.Empty).Trim();
        if (cleaned.Length == 0)
            return null;
        if (cleaned.Length > FieldLengths.AiConversationId)
            return cleaned[..FieldLengths.AiConversationId];
        return cleaned;
    }
}
