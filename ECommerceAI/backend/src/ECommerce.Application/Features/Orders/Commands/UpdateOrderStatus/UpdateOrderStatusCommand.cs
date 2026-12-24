using ECommerce.Application.Abstractions;
using ECommerce.Application.Features.Orders;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Enums;
using ECommerce.Domain.Exceptions;
using FluentValidation;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Orders.Commands.UpdateOrderStatus;

public record UpdateOrderStatusCommand : IRequest<OrderDto>
{
    public int Id { get; init; }

    public OrderStatus Status { get; init; }
}

public sealed class UpdateOrderStatusCommandValidator : AbstractValidator<UpdateOrderStatusCommand>
{
    public UpdateOrderStatusCommandValidator()
    {
        RuleFor(command => command.Id).GreaterThan(0);
        RuleFor(command => command.Status).IsInEnum();
    }
}

public sealed class UpdateOrderStatusCommandHandler : IRequestHandler<UpdateOrderStatusCommand, OrderDto>
{
    private readonly IApplicationDbContext _db;

    public UpdateOrderStatusCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<OrderDto> Handle(UpdateOrderStatusCommand request, CancellationToken cancellationToken)
    {
        var order = await _db.Orders
            .Include(item => item.Items)
            .FirstOrDefaultAsync(item => item.Id == request.Id, cancellationToken);

        if (order is null)
            throw new NotFoundException($"Order {request.Id} was not found.");

        var productIds = order.Items.Select(item => item.ProductId).ToList();
        var products = await _db.Products
            .Where(product => productIds.Contains(product.Id))
            .ToDictionaryAsync(product => product.Id, cancellationToken);

        order.ChangeStatus(request.Status, products);
        await _db.SaveChangesAsync(cancellationToken);

        return await _db.Orders
            .AsNoTracking()
            .Where(item => item.Id == order.Id)
            .Select(OrderMapper.Projection)
            .FirstAsync(cancellationToken);
    }
}
