using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using ECommerce.Application.Features.Cart;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Cart.Queries.GetCart;

public record GetCartQuery(Guid CustomerId) : IRequest<CartDto>;

public sealed class GetCartQueryValidator : AbstractValidator<GetCartQuery>
{
    public GetCartQueryValidator()
    {
        RuleFor(query => query.CustomerId).NotEmpty();
    }
}

public sealed class GetCartQueryHandler : IRequestHandler<GetCartQuery, CartDto>
{
    private readonly IApplicationDbContext _db;

    public GetCartQueryHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<CartDto> Handle(GetCartQuery request, CancellationToken cancellationToken)
    {
        var cart = await CartLoader.GetOrCreateAsync(_db, request.CustomerId, cancellationToken);
        return await CartLoader.ToDtoAsync(_db, cart.Id, cancellationToken);
    }
}
