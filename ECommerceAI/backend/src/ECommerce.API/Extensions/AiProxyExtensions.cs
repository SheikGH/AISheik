using System.Security.Claims;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Domain.Constants;
using Microsoft.AspNetCore.Mvc;

namespace ECommerce.API.Extensions;

public static class AiProxyExtensions
{
    public static AiCallerContext CreateUserCaller(this HttpContext httpContext)
    {
        if (!CurrentUser.TryGetUserId(httpContext.User, out var userId))
            throw new InvalidOperationException("Authenticated user id is required for AI calls.");

        var email = httpContext.User.FindFirstValue(ClaimTypes.Email)
            ?? httpContext.User.FindFirstValue("email");

        var roles = httpContext.User.FindAll(ClaimTypes.Role)
            .Select(claim => claim.Value)
            .Where(role => !string.IsNullOrWhiteSpace(role))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();

        return new AiCallerContext(
            UserId: userId,
            Email: email,
            Roles: roles,
            CorrelationId: httpContext.TraceIdentifier,
            IsServiceCall: false);
    }

    public static AiCallerContext CreateServiceCaller(this HttpContext httpContext) =>
        new(
            UserId: null,
            Email: null,
            Roles: ["Service"],
            CorrelationId: httpContext.TraceIdentifier,
            IsServiceCall: true);

    public static async Task<IActionResult> ProxyAiAsync(
        this ControllerBase controller,
        IAiServiceClient aiClient,
        string method,
        string relativePath,
        AiCallerContext caller,
        CancellationToken cancellationToken,
        IReadOnlyDictionary<string, string>? query = null)
    {
        Stream? body = null;
        string? contentType = null;

        if (HttpMethods.IsPost(method)
            || HttpMethods.IsPut(method)
            || HttpMethods.IsPatch(method))
        {
            body = controller.Request.Body;
            contentType = controller.Request.ContentType;
        }

        var result = await aiClient.SendAsync(
            method,
            relativePath,
            body,
            contentType,
            query,
            caller,
            cancellationToken);

        return controller.ToAiActionResult(result);
    }

    public static IActionResult ToAiActionResult(this ControllerBase controller, AiProxyResult result)
    {
        var contentType = string.IsNullOrWhiteSpace(result.ContentType)
            ? "application/json"
            : result.ContentType;

        // ContentResult preserves the AI service status code and snake_case JSON body.
        return new ContentResult
        {
            StatusCode = result.StatusCode,
            ContentType = contentType,
            Content = System.Text.Encoding.UTF8.GetString(result.Body)
        };
    }

    public static bool IsAdmin(this ClaimsPrincipal user) =>
        user.IsInRole(AppRoles.Admin);
}
