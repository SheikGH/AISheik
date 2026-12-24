using ECommerce.API.Extensions;
using ECommerce.API.RateLimiting;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Domain.Constants;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;

namespace ECommerce.API.Controllers;

/// <summary>
/// Browser-facing AI BFF. Angular calls these routes; ASP.NET validates the user JWT
/// and forwards to the internal Python AI service with a short-lived internal token.
/// </summary>
[ApiController]
[Produces("application/json")]
[Route("api/ai")]
public class AiController : ControllerBase
{
    private readonly IAiServiceClient _aiClient;
    private readonly IAiRunOwnershipService _runOwnership;
    private readonly ILogger<AiController> _logger;

    public AiController(
        IAiServiceClient aiClient,
        IAiRunOwnershipService runOwnership,
        ILogger<AiController> logger)
    {
        _aiClient = aiClient;
        _runOwnership = runOwnership;
        _logger = logger;
    }

    /// <summary>
    /// Health remains anonymous for the chatbot status pill.
    /// Soft IP rate limit only — high permit so normal UI checks stay fine.
    /// ASP.NET still authenticates to Python with a service internal token.
    /// </summary>
    [AllowAnonymous]
    [EnableRateLimiting(AiRateLimitPolicies.Health)]
    [HttpGet("health")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    [ProducesResponseType(StatusCodes.Status503ServiceUnavailable)]
    public Task<IActionResult> Health(CancellationToken cancellationToken) =>
        this.ProxyAiAsync(
            _aiClient,
            HttpMethods.Get,
            "/api/ai/health",
            HttpContext.CreateServiceCaller(),
            cancellationToken);

    [Authorize(Roles = $"{AppRoles.User},{AppRoles.Admin}")]
    [EnableRateLimiting(AiRateLimitPolicies.Chat)]
    [HttpPost("chat")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    [ProducesResponseType(StatusCodes.Status503ServiceUnavailable)]
    public async Task<IActionResult> Chat(CancellationToken cancellationToken)
    {
        var caller = HttpContext.CreateUserCaller();
        var result = await _aiClient.SendAsync(
            HttpMethods.Post,
            "/api/ai/chat",
            Request.Body,
            Request.ContentType,
            query: null,
            caller,
            cancellationToken);

        if (result.StatusCode is >= StatusCodes.Status200OK and < StatusCodes.Status300MultipleChoices
            && caller.UserId is Guid userId)
        {
            await TryRegisterChatOwnershipAsync(result.Body, userId, cancellationToken);
        }

        return this.ToAiActionResult(result);
    }

    /// <summary>
    /// Phase 9 Unit 5 — approve or reject a paused consequential (simulated) action.
    /// Proxies to Python /api/ai/approvals/decision on the caller-owned conversation thread.
    /// </summary>
    [Authorize(Roles = $"{AppRoles.User},{AppRoles.Admin}")]
    [EnableRateLimiting(AiRateLimitPolicies.Chat)]
    [HttpPost("approvals/decision")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    [ProducesResponseType(StatusCodes.Status503ServiceUnavailable)]
    public Task<IActionResult> ApprovalDecision(CancellationToken cancellationToken) =>
        this.ProxyAiAsync(
            _aiClient,
            HttpMethods.Post,
            "/api/ai/approvals/decision",
            HttpContext.CreateUserCaller(),
            cancellationToken);

    [Authorize(Roles = $"{AppRoles.User},{AppRoles.Admin}")]
    [EnableRateLimiting(AiRateLimitPolicies.Feedback)]
    [HttpPost("feedback")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    [ProducesResponseType(StatusCodes.Status503ServiceUnavailable)]
    public async Task<IActionResult> Feedback(CancellationToken cancellationToken)
    {
        var caller = HttpContext.CreateUserCaller();
        if (caller.UserId is not Guid userId)
            return Unauthorized();

        await using var bufferedBody = new MemoryStream();
        await Request.Body.CopyToAsync(bufferedBody, cancellationToken);
        var bodyBytes = bufferedBody.ToArray();

        if (!AiRunOwnershipResponseParser.TryReadFeedbackRunId(bodyBytes, out var runId)
            || string.IsNullOrWhiteSpace(runId))
        {
            return BadRequest(new ProblemDetails
            {
                Status = StatusCodes.Status400BadRequest,
                Title = "Bad Request",
                Detail = "Feedback run_id is required.",
                Instance = Request.Path
            });
        }

        var lookup = await _runOwnership.LookupAsync(runId, cancellationToken);
        if (lookup.Status == AiRunOwnershipLookupStatus.DatabaseUnavailable)
        {
            _logger.LogWarning(
                "Feedback ownership store unavailable | category=ownership_store_failure correlation={CorrelationId}",
                HttpContext.TraceIdentifier);
            return StatusCode(StatusCodes.Status503ServiceUnavailable, new ProblemDetails
            {
                Status = StatusCodes.Status503ServiceUnavailable,
                Title = "Service Unavailable",
                Detail = "Feedback ownership could not be verified. Please try again.",
                Instance = Request.Path
            });
        }

        if (lookup.Status == AiRunOwnershipLookupStatus.NotFound || lookup.OwnerUserId is null)
        {
            return NotFound(new ProblemDetails
            {
                Status = StatusCodes.Status404NotFound,
                Title = "Not Found",
                Detail = "No ownership record was found for this run.",
                Instance = Request.Path
            });
        }

        if (lookup.OwnerUserId.Value != userId)
        {
            return StatusCode(StatusCodes.Status403Forbidden, new ProblemDetails
            {
                Status = StatusCodes.Status403Forbidden,
                Title = "Forbidden",
                Detail = "You cannot submit feedback for this run.",
                Instance = Request.Path
            });
        }

        bufferedBody.Position = 0;
        var result = await _aiClient.SendAsync(
            HttpMethods.Post,
            "/api/ai/feedback",
            bufferedBody,
            Request.ContentType ?? "application/json",
            query: null,
            caller,
            cancellationToken);

        return this.ToAiActionResult(result);
    }

    [Authorize(Roles = $"{AppRoles.User},{AppRoles.Admin}")]
    [EnableRateLimiting(AiRateLimitPolicies.Models)]
    [HttpGet("models")]
    [ProducesResponseType(StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status429TooManyRequests)]
    public Task<IActionResult> Models(CancellationToken cancellationToken) =>
        this.ProxyAiAsync(
            _aiClient,
            HttpMethods.Get,
            "/api/ai/models",
            HttpContext.CreateUserCaller(),
            cancellationToken);

    private async Task TryRegisterChatOwnershipAsync(
        byte[] responseBody,
        Guid userId,
        CancellationToken cancellationToken)
    {
        if (!AiRunOwnershipResponseParser.TryReadChatOwnershipFields(
                responseBody,
                out var runId,
                out var conversationId)
            || string.IsNullOrWhiteSpace(runId))
        {
            return;
        }

        var registration = await _runOwnership.TryRegisterAsync(
            userId,
            runId,
            conversationId,
            cancellationToken);

        switch (registration)
        {
            case AiRunOwnershipRegistrationResult.Registered:
            case AiRunOwnershipRegistrationResult.AlreadyOwnedByCaller:
                break;
            case AiRunOwnershipRegistrationResult.ConflictDifferentOwner:
                _logger.LogWarning(
                    "Skipped AI run ownership registration due to owner conflict | userPresent={UserPresent}",
                    true);
                break;
            case AiRunOwnershipRegistrationResult.PersistenceFailed:
                _logger.LogWarning(
                    "AI chat succeeded but run ownership was not persisted | userPresent={UserPresent}",
                    true);
                break;
        }
    }
}
