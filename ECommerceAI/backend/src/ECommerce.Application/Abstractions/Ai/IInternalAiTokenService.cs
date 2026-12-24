namespace ECommerce.Application.Abstractions.Ai;

/// <summary>
/// Issues short-lived internal JWTs for ASP.NET Core → Python AI service authentication.
/// Uses a dedicated signing key (not the browser access-token secret).
/// </summary>
public interface IInternalAiTokenService
{
    string CreateToken(AiCallerContext caller);
}
