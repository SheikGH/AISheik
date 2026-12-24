using System.Security.Claims;
using Microsoft.AspNetCore.Mvc;

namespace ECommerce.API.Extensions;

public static class CurrentUser
{
    public static bool TryGetUserId(ClaimsPrincipal user, out Guid userId)
    {
        userId = Guid.Empty;
        var value = user.FindFirstValue(ClaimTypes.NameIdentifier)
            ?? user.FindFirstValue("sub");

        return Guid.TryParse(value, out userId) && userId != Guid.Empty;
    }

    public static UnauthorizedObjectResult Unauthorized(HttpRequest request)
    {
        return new UnauthorizedObjectResult(new ProblemDetails
        {
            Status = StatusCodes.Status401Unauthorized,
            Title = "Unauthorized",
            Detail = "A valid JWT bearer token is required.",
            Instance = request.Path
        });
    }
}
