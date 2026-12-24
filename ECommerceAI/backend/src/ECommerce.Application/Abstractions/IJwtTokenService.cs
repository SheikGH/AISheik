namespace ECommerce.Application.Abstractions;

public interface IJwtTokenService
{
    (string Token, DateTime ExpiresAtUtc) CreateToken(
        Guid userId,
        string email,
        string fullName,
        IEnumerable<string> roles);
}
