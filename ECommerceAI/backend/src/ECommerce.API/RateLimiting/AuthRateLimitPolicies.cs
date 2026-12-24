namespace ECommerce.API.RateLimiting;

/// <summary>
/// Named ASP.NET rate-limit policies for anonymous auth routes.
/// </summary>
public static class AuthRateLimitPolicies
{
    public const string Login = "auth-login";
    public const string Register = "auth-register";
}
