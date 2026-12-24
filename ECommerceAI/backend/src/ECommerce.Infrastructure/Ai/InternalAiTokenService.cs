using System.IdentityModel.Tokens.Jwt;
using System.Security.Claims;
using System.Text;
using ECommerce.Application.Abstractions.Ai;
using Microsoft.Extensions.Options;
using Microsoft.IdentityModel.Tokens;

namespace ECommerce.Infrastructure.Ai;

public sealed class InternalAiTokenService : IInternalAiTokenService
{
    public const string TokenUseClaim = "token_use";
    public const string TokenUseAiInternal = "ai_internal";
    public const string ServiceSubject = "service";

    private readonly InternalAiJwtSettings _settings;

    public InternalAiTokenService(IOptions<InternalAiJwtSettings> settings)
    {
        _settings = settings.Value;
    }

    public string CreateToken(AiCallerContext caller)
    {
        if (string.IsNullOrWhiteSpace(_settings.Key) || _settings.Key.Length < 32)
            throw new InvalidOperationException("Internal AI JWT key must be configured and at least 32 characters.");

        var expiryMinutes = _settings.ExpiryMinutes <= 0 ? 5 : _settings.ExpiryMinutes;
        var expiresAt = DateTime.UtcNow.AddMinutes(expiryMinutes);

        var subject = caller.IsServiceCall || caller.UserId is null
            ? ServiceSubject
            : caller.UserId.Value.ToString("D");

        var issuedAt = DateTime.UtcNow;
        var claims = new List<Claim>
        {
            new(JwtRegisteredClaimNames.Sub, subject),
            new(JwtRegisteredClaimNames.Jti, Guid.NewGuid().ToString("N")),
            new(JwtRegisteredClaimNames.Iat, EpochTime.GetIntDate(issuedAt).ToString(), ClaimValueTypes.Integer64),
            new(TokenUseClaim, TokenUseAiInternal),
            new("correlation_id", caller.CorrelationId)
        };

        if (!caller.IsServiceCall && caller.UserId is Guid userId)
            claims.Add(new Claim(ClaimTypes.NameIdentifier, userId.ToString("D")));

        // Phase 4: do not put email into internal AI tokens (unused by AI authz; reduces PII in tokens).

        foreach (var role in caller.Roles.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!string.IsNullOrWhiteSpace(role))
                claims.Add(new Claim(ClaimTypes.Role, role));
        }

        if (caller.IsServiceCall)
            claims.Add(new Claim(ClaimTypes.Role, "Service"));

        var key = new SymmetricSecurityKey(Encoding.UTF8.GetBytes(_settings.Key));
        var credentials = new SigningCredentials(key, SecurityAlgorithms.HmacSha256);
        var token = new JwtSecurityToken(
            issuer: _settings.Issuer,
            audience: _settings.Audience,
            claims: claims,
            notBefore: issuedAt.AddSeconds(-5),
            expires: expiresAt,
            signingCredentials: credentials);

        return new JwtSecurityTokenHandler().WriteToken(token);
    }
}
