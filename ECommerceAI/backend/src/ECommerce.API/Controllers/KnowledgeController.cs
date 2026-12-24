using ECommerce.API.Extensions;
using ECommerce.API.RateLimiting;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Domain.Constants;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;

namespace ECommerce.API.Controllers;

/// <summary>
/// Browser-facing knowledge BFF. Admin mutations use ASP.NET Admin role (not X-Admin-Key).
/// </summary>
[ApiController]
[Produces("application/json")]
[Route("api/knowledge")]
public class KnowledgeController : ControllerBase
{
    private readonly IAiServiceClient _aiClient;

    public KnowledgeController(IAiServiceClient aiClient)
    {
        _aiClient = aiClient;
    }

    [Authorize(Roles = AppRoles.Admin)]
    [EnableRateLimiting(AiRateLimitPolicies.KnowledgeAdminRead)]
    [HttpGet("status")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    public Task<IActionResult> Status(CancellationToken cancellationToken) =>
        this.ProxyAiAsync(
            _aiClient,
            HttpMethods.Get,
            "/api/knowledge/status",
            HttpContext.CreateUserCaller(),
            cancellationToken);

    [Authorize(Roles = AppRoles.Admin)]
    [EnableRateLimiting(AiRateLimitPolicies.KnowledgeAdminRead)]
    [HttpGet("documents")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    public Task<IActionResult> ListDocuments(CancellationToken cancellationToken) =>
        this.ProxyAiAsync(
            _aiClient,
            HttpMethods.Get,
            "/api/knowledge/documents",
            HttpContext.CreateUserCaller(),
            cancellationToken);

    [Authorize(Roles = $"{AppRoles.User},{AppRoles.Admin}")]
    [EnableRateLimiting(AiRateLimitPolicies.KnowledgeAsk)]
    [HttpPost("ask")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    public Task<IActionResult> Ask(CancellationToken cancellationToken) =>
        this.ProxyAiAsync(
            _aiClient,
            HttpMethods.Post,
            "/api/knowledge/ask",
            HttpContext.CreateUserCaller(),
            cancellationToken);

    [Authorize(Roles = AppRoles.Admin)]
    [EnableRateLimiting(AiRateLimitPolicies.KnowledgeAdminMutation)]
    [HttpPost("ingest")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    public Task<IActionResult> Ingest(CancellationToken cancellationToken) =>
        this.ProxyAiAsync(
            _aiClient,
            HttpMethods.Post,
            "/api/knowledge/ingest",
            HttpContext.CreateUserCaller(),
            cancellationToken);

    /// <summary>
    /// Matches Python: DELETE /api/knowledge/documents?source_path=...
    /// </summary>
    [Authorize(Roles = AppRoles.Admin)]
    [EnableRateLimiting(AiRateLimitPolicies.KnowledgeAdminMutation)]
    [HttpDelete("documents")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    public Task<IActionResult> DeleteDocument(
        [FromQuery(Name = "source_path")] string sourcePath,
        CancellationToken cancellationToken)
    {
        var query = new Dictionary<string, string>
        {
            ["source_path"] = sourcePath ?? string.Empty
        };

        return this.ProxyAiAsync(
            _aiClient,
            HttpMethods.Delete,
            "/api/knowledge/documents",
            HttpContext.CreateUserCaller(),
            cancellationToken,
            query);
    }
}
