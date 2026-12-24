namespace ECommerce.Application.Abstractions.Ai;

public enum AiRunOwnershipRegistrationResult
{
    Registered = 0,
    AlreadyOwnedByCaller = 1,
    ConflictDifferentOwner = 2,
    Skipped = 3,
    PersistenceFailed = 4
}
