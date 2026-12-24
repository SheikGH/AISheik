namespace ECommerce.Application.DTOs;

public class AuthResponseDto
{
    public Guid UserId { get; set; }

    public string Email { get; set; } = string.Empty;

    public string FullName { get; set; } = string.Empty;

    public IReadOnlyList<string> Roles { get; set; } = [];

    public string Token { get; set; } = string.Empty;

    public DateTime ExpiresAtUtc { get; set; }
}
