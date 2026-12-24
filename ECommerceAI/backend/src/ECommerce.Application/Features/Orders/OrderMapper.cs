using System.Linq.Expressions;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Entities;

namespace ECommerce.Application.Features.Orders;

internal static class OrderMapper
{
    public static readonly Expression<Func<Order, OrderDto>> Projection = order => new OrderDto
    {
        Id = order.Id,
        CustomerId = order.CustomerId,
        OrderDate = order.OrderDate,
        Status = order.Status,
        Subtotal = order.Subtotal,
        Total = order.Total,
        Items = order.Items
            .OrderBy(item => item.Id)
            .Select(item => new OrderItemDto
            {
                Id = item.Id,
                ProductId = item.ProductId,
                ProductName = item.ProductName,
                UnitPrice = item.UnitPrice,
                Quantity = item.Quantity,
                LineTotal = item.LineTotal
            })
            .ToList()
    };
}
