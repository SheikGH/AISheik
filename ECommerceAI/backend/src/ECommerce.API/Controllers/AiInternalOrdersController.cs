using ECommerce.API.Extensions;
using ECommerce.API.RateLimiting;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using ECommerce.Application.Features.Orders.Commands.CancelMyOrder;
using ECommerce.Application.Features.Orders.Commands.CreateOrder;
using ECommerce.Application.Features.Orders.Queries.GetCustomerOrders;
using ECommerce.Application.Features.Orders.Queries.GetOrderById;
using ECommerce.Infrastructure.Ai;
using MediatR;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;

namespace ECommerce.API.Controllers;

/// <summary>
/// Internal order API for the AI service (not the Angular BFF).
/// Reads plus customer cancel/place after HITL. Identity comes only from a validated
/// internal AI JWT subject — never from query/body customer ids.
/// </summary>
[ApiController]
[Authorize(Policy = InternalAiAuthDefaults.UserPolicy)]
[EnableRateLimiting(AiRateLimitPolicies.InternalOrders)]
[Produces("application/json")]
[Route("api/ai-internal/orders")]
public class AiInternalOrdersController : ControllerBase
{
    private readonly IMediator _mediator;

    public AiInternalOrdersController(IMediator mediator)
    {
        _mediator = mediator;
    }

    [HttpGet]
    [ProducesResponseType(typeof(PagedResult<OrderDto>), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<ActionResult<PagedResult<OrderDto>>> GetMine(
        [FromQuery] int page = PaginationDefaults.DefaultPage,
        [FromQuery] int pageSize = PaginationDefaults.DefaultPageSize,
        CancellationToken cancellationToken = default)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        // Ignore any client-supplied customer id; bind only from verified subject.
        var result = await _mediator.Send(
            new GetCustomerOrdersQuery
            {
                CustomerId = userId,
                Page = page,
                PageSize = pageSize
            },
            cancellationToken);

        return Ok(result);
    }

    [HttpGet("{id:int}")]
    [ProducesResponseType(typeof(OrderDto), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<ActionResult<OrderDto>> GetById(int id, CancellationToken cancellationToken)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        var result = await _mediator.Send(new GetOrderByIdQuery(id), cancellationToken);

        // No admin bypass on this surface — chatbot sees only the caller's own orders.
        if (result.CustomerId != userId)
        {
            return NotFound(new ProblemDetails
            {
                Status = StatusCodes.Status404NotFound,
                Title = "Resource not found",
                Detail = $"Order {id} was not found.",
                Instance = Request.Path
            });
        }

        return Ok(result);
    }

    /// <summary>
    /// Place an order from the caller's current cart. Used after AI HITL approval.
    /// </summary>
    [HttpPost]
    [ProducesResponseType(typeof(OrderDto), StatusCodes.Status201Created)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status409Conflict)]
    public async Task<ActionResult<OrderDto>> PlaceMine(CancellationToken cancellationToken)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        var result = await _mediator.Send(new CreateOrderCommand(userId), cancellationToken);
        return CreatedAtAction(nameof(GetById), new { id = result.Id }, result);
    }

    /// <summary>
    /// Cancel the caller's own order (Pending/Processing). Used after AI HITL approval.
    /// </summary>
    [HttpPost("{id:int}/cancel")]
    [ProducesResponseType(typeof(OrderDto), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status409Conflict)]
    public async Task<ActionResult<OrderDto>> CancelMine(int id, CancellationToken cancellationToken)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        var result = await _mediator.Send(new CancelMyOrderCommand(userId, id), cancellationToken);
        return Ok(result);
    }
}
