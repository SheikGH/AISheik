using ECommerce.Application.Abstractions;
using ECommerce.Application.Features.Cart;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Cart.Commands.ClearCart;

public record ClearCartCommand(Guid CustomerId) : IRequest<Unit>;

public sealed class ClearCartCommandValidator : AbstractValidator<ClearCartCommand>
{
    public ClearCartCommandValidator()
    {
        RuleFor(command => command.CustomerId).NotEmpty();
    }
}

public sealed class ClearCartCommandHandler : IRequestHandler<ClearCartCommand, Unit>
{
    private readonly IApplicationDbContext _db;

    public ClearCartCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<Unit> Handle(ClearCartCommand request, CancellationToken cancellationToken)
    {
        var cart = await CartLoader.FindAsync(_db, request.CustomerId, cancellationToken);

        if (cart is null)
            return Unit.Value;

        cart.Clear();
        await _db.SaveChangesAsync(cancellationToken);
        return Unit.Value;
    }
}
