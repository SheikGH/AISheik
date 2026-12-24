using ECommerce.API.Extensions;
using ECommerce.Application.DTOs;
using ECommerce.Application.Features.Cart.Commands.AddCartItem;
using ECommerce.Application.Features.Cart.Commands.ClearCart;
using ECommerce.Application.Features.Cart.Commands.RemoveCartItem;
using ECommerce.Application.Features.Cart.Commands.UpdateCartItem;
using ECommerce.Application.Features.Cart.Queries.GetCart;
using ECommerce.Domain.Constants;
using MediatR;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;

namespace ECommerce.API.Controllers;

[Authorize(Roles = AppRoles.User)]
[ApiController]
[Produces("application/json")]
[Route("api/cart")]
public class CartController : ControllerBase
{
    private readonly IMediator _mediator;

    public CartController(IMediator mediator)
    {
        _mediator = mediator;
    }

    [HttpGet]
    [ProducesResponseType(typeof(CartDto), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<ActionResult<CartDto>> Get(CancellationToken cancellationToken)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        var result = await _mediator.Send(new GetCartQuery(userId), cancellationToken);
        return Ok(result);
    }

    [HttpPost("items")]
    [ProducesResponseType(typeof(CartDto), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status409Conflict)]
    public async Task<ActionResult<CartDto>> AddItem(
        AddCartItemCommand command,
        CancellationToken cancellationToken)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        var result = await _mediator.Send(command with { CustomerId = userId }, cancellationToken);
        return Ok(result);
    }

    [HttpPut("items/{productId:int}")]
    [ProducesResponseType(typeof(CartDto), StatusCodes.Status200OK)]
    [ProducesResponseType(StatusCodes.Status400BadRequest)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    [ProducesResponseType(StatusCodes.Status409Conflict)]
    public async Task<ActionResult<CartDto>> UpdateItem(
        int productId,
        UpdateCartItemCommand command,
        CancellationToken cancellationToken)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        var result = await _mediator.Send(
            command with { CustomerId = userId, ProductId = productId },
            cancellationToken);

        return Ok(result);
    }

    [HttpDelete("items/{productId:int}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    [ProducesResponseType(StatusCodes.Status404NotFound)]
    public async Task<IActionResult> RemoveItem(int productId, CancellationToken cancellationToken)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        await _mediator.Send(new RemoveCartItemCommand(userId, productId), cancellationToken);
        return NoContent();
    }

    [HttpDelete]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    [ProducesResponseType(StatusCodes.Status401Unauthorized)]
    [ProducesResponseType(StatusCodes.Status403Forbidden)]
    public async Task<IActionResult> Clear(CancellationToken cancellationToken)
    {
        if (!CurrentUser.TryGetUserId(User, out var userId))
            return CurrentUser.Unauthorized(Request);

        await _mediator.Send(new ClearCartCommand(userId), cancellationToken);
        return NoContent();
    }
}
