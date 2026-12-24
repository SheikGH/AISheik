namespace ECommerce.Application.Abstractions.Ai;

public enum AiRunOwnershipLookupStatus
{
    Found = 0,
    NotFound = 1,
    DatabaseUnavailable = 2
}

public sealed record AiRunOwnershipLookupResult(
    AiRunOwnershipLookupStatus Status,
    Guid? OwnerUserId);
