using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using ECommerce.Application.Features.Orders;
using ECommerce.Domain.Enums;
using ECommerce.Domain.Exceptions;
using FluentValidation;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Orders.Commands.CancelMyOrder;

/// <summary>
/// Customer-owned cancel (Pending/Processing). Used by AI-internal write path after HITL.
/// Identity must come from the authenticated subject — never from a client-supplied customer id alone.
/// </summary>
public record CancelMyOrderCommand(Guid CustomerId, int OrderId) : IRequest<OrderDto>;

public sealed class CancelMyOrderCommandValidator : AbstractValidator<CancelMyOrderCommand>
{
    public CancelMyOrderCommandValidator()
    {
        RuleFor(command => command.CustomerId).NotEmpty();
        RuleFor(command => command.OrderId).GreaterThan(0);
    }
}

public sealed class CancelMyOrderCommandHandler : IRequestHandler<CancelMyOrderCommand, OrderDto>
{
    private readonly IApplicationDbContext _db;

    public CancelMyOrderCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<OrderDto> Handle(CancelMyOrderCommand request, CancellationToken cancellationToken)
    {
        var order = await _db.Orders
            .Include(item => item.Items)
            .FirstOrDefaultAsync(item => item.Id == request.OrderId, cancellationToken);

        // Same fail-closed pattern as ai-internal get: other customers see Not Found.
        if (order is null || order.CustomerId != request.CustomerId)
            throw new NotFoundException($"Order {request.OrderId} was not found.");

        var productIds = order.Items.Select(item => item.ProductId).ToList();
        var products = await _db.Products
            .Where(product => productIds.Contains(product.Id))
            .ToDictionaryAsync(product => product.Id, cancellationToken);

        order.ChangeStatus(OrderStatus.Cancelled, products);
        await _db.SaveChangesAsync(cancellationToken);

        return await _db.Orders
            .AsNoTracking()
            .Where(item => item.Id == order.Id)
            .Select(OrderMapper.Projection)
            .FirstAsync(cancellationToken);
    }
}
