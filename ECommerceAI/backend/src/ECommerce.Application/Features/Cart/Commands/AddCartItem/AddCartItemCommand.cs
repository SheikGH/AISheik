using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using ECommerce.Application.Features.Cart;
using ECommerce.Domain.Exceptions;
using FluentValidation;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Cart.Commands.AddCartItem;

public record AddCartItemCommand : IRequest<CartDto>
{
    public Guid CustomerId { get; init; }

    public int ProductId { get; init; }

    public int Quantity { get; init; }
}

public sealed class AddCartItemCommandValidator : AbstractValidator<AddCartItemCommand>
{
    public AddCartItemCommandValidator()
    {
        RuleFor(command => command.CustomerId).NotEmpty();
        RuleFor(command => command.ProductId).GreaterThan(0);
        RuleFor(command => command.Quantity).GreaterThan(0);
    }
}

public sealed class AddCartItemCommandHandler : IRequestHandler<AddCartItemCommand, CartDto>
{
    private readonly IApplicationDbContext _db;

    public AddCartItemCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<CartDto> Handle(AddCartItemCommand request, CancellationToken cancellationToken)
    {
        var product = await _db.Products
            .FirstOrDefaultAsync(item => item.Id == request.ProductId, cancellationToken);

        if (product is null)
            throw new NotFoundException($"Product {request.ProductId} was not found.");

        var cart = await CartLoader.GetOrCreateAsync(_db, request.CustomerId, cancellationToken);
        cart.AddOrIncrease(product, request.Quantity);
        await _db.SaveChangesAsync(cancellationToken);

        return await CartLoader.ToDtoAsync(_db, cart.Id, cancellationToken);
    }
}
