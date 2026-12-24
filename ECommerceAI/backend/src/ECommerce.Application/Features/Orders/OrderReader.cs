using ECommerce.Application.Abstractions;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Enums;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Orders;

internal static class OrderReader
{
    public static async Task<PagedResult<OrderDto>> GetPageAsync(
        IApplicationDbContext db,
        int page,
        int pageSize,
        Guid? customerId,
        OrderStatus? status,
        CancellationToken cancellationToken)
    {
        var orders = db.Orders.AsNoTracking().AsQueryable();

        if (customerId.HasValue)
            orders = orders.Where(order => order.CustomerId == customerId.Value);

        if (status.HasValue)
            orders = orders.Where(order => order.Status == status.Value);

        var totalCount = await orders.CountAsync(cancellationToken);

        var items = await orders
            .OrderByDescending(order => order.OrderDate)
            .ThenByDescending(order => order.Id)
            .Skip((page - 1) * pageSize)
            .Take(pageSize)
            .Select(OrderMapper.Projection)
            .ToListAsync(cancellationToken);

        return PagedResult<OrderDto>.Create(items, page, pageSize, totalCount);
    }
}
