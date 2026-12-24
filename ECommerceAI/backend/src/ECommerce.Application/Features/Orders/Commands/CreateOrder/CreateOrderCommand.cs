using ECommerce.Application.Abstractions;
using ECommerce.Application.Features.Orders;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Entities;
using ECommerce.Domain.Exceptions;
using FluentValidation;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Orders.Commands.CreateOrder;

public record CreateOrderCommand(Guid CustomerId) : IRequest<OrderDto>;

public sealed class CreateOrderCommandValidator : AbstractValidator<CreateOrderCommand>
{
    public CreateOrderCommandValidator()
    {
        RuleFor(command => command.CustomerId).NotEmpty();
    }
}

public sealed class CreateOrderCommandHandler : IRequestHandler<CreateOrderCommand, OrderDto>
{
    private readonly IApplicationDbContext _db;

    public CreateOrderCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<OrderDto> Handle(CreateOrderCommand request, CancellationToken cancellationToken)
    {
        var cart = await _db.Carts
            .Include(item => item.Items)
            .ThenInclude(item => item.Product)
            .FirstOrDefaultAsync(item => item.CustomerId == request.CustomerId, cancellationToken);

        if (cart is null || cart.Items.Count == 0)
            throw new ConflictException("The cart is empty.");

        var order = Order.Place(cart);
        _db.Orders.Add(order);
        await _db.SaveChangesAsync(cancellationToken);

        return await _db.Orders
            .AsNoTracking()
            .Where(item => item.Id == order.Id)
            .Select(OrderMapper.Projection)
            .FirstAsync(cancellationToken);
    }
}
