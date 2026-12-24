namespace ECommerce.Application.Abstractions;

public interface IIdentityService
{
    Task<(Guid UserId, string Email, string FullName, IReadOnlyList<string> Roles)> RegisterAsync(
        string email,
        string password,
        string fullName,
        CancellationToken cancellationToken = default);

    Task<(Guid UserId, string Email, string FullName, IReadOnlyList<string> Roles)> ValidateCredentialsAsync(
        string email,
        string password,
        CancellationToken cancellationToken = default);
}
