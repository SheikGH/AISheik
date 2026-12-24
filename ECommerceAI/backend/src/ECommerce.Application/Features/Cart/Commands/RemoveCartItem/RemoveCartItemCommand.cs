using ECommerce.Application.Abstractions;
using ECommerce.Application.Features.Cart;
using ECommerce.Domain.Exceptions;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Cart.Commands.RemoveCartItem;

public record RemoveCartItemCommand(Guid CustomerId, int ProductId) : IRequest<Unit>;

public sealed class RemoveCartItemCommandValidator : AbstractValidator<RemoveCartItemCommand>
{
    public RemoveCartItemCommandValidator()
    {
        RuleFor(command => command.CustomerId).NotEmpty();
        RuleFor(command => command.ProductId).GreaterThan(0);
    }
}

public sealed class RemoveCartItemCommandHandler : IRequestHandler<RemoveCartItemCommand, Unit>
{
    private readonly IApplicationDbContext _db;

    public RemoveCartItemCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<Unit> Handle(RemoveCartItemCommand request, CancellationToken cancellationToken)
    {
        var cart = await CartLoader.FindAsync(_db, request.CustomerId, cancellationToken);

        if (cart is null)
            throw new NotFoundException($"Product {request.ProductId} is not in the cart.");

        cart.Remove(request.ProductId);
        await _db.SaveChangesAsync(cancellationToken);
        return Unit.Value;
    }
}
