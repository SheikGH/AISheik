using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using ECommerce.Application.Features.Cart;
using ECommerce.Domain.Exceptions;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Cart.Commands.UpdateCartItem;

public record UpdateCartItemCommand : IRequest<CartDto>
{
    public Guid CustomerId { get; init; }

    public int ProductId { get; init; }

    public int Quantity { get; init; }
}

public sealed class UpdateCartItemCommandValidator : AbstractValidator<UpdateCartItemCommand>
{
    public UpdateCartItemCommandValidator()
    {
        RuleFor(command => command.CustomerId).NotEmpty();
        RuleFor(command => command.ProductId).GreaterThan(0);
        RuleFor(command => command.Quantity).GreaterThan(0);
    }
}

public sealed class UpdateCartItemCommandHandler : IRequestHandler<UpdateCartItemCommand, CartDto>
{
    private readonly IApplicationDbContext _db;

    public UpdateCartItemCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<CartDto> Handle(UpdateCartItemCommand request, CancellationToken cancellationToken)
    {
        var cart = await CartLoader.FindAsync(_db, request.CustomerId, cancellationToken);
        var item = cart?.Items.FirstOrDefault(cartItem => cartItem.ProductId == request.ProductId);

        if (cart is null || item?.Product is null)
            throw new NotFoundException($"Product {request.ProductId} is not in the cart.");

        cart.SetQuantity(item.Product, request.Quantity);
        await _db.SaveChangesAsync(cancellationToken);

        return await CartLoader.ToDtoAsync(_db, cart.Id, cancellationToken);
    }
}
