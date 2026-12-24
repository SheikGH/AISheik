using ECommerce.Application.DTOs;
using CartEntity = ECommerce.Domain.Entities.Cart;

namespace ECommerce.Application.Features.Cart;

internal static class CartMapper
{
    public static CartDto ToDto(CartEntity cart)
    {
        var items = cart.Items
            .OrderBy(item => item.Product?.Name)
            .Select(item =>
            {
                var unitPrice = item.Product?.Price ?? 0m;
                return new CartItemDto
                {
                    Id = item.Id,
                    ProductId = item.ProductId,
                    ProductName = item.Product?.Name ?? string.Empty,
                    UnitPrice = unitPrice,
                    Quantity = item.Quantity,
                    LineTotal = unitPrice * item.Quantity,
                    ImageUrl = item.Product?.ImageUrl,
                    StockQuantity = item.Product?.StockQuantity ?? 0,
                    IsProductActive = item.Product?.IsActive ?? false
                };
            })
            .ToList();

        return new CartDto
        {
            Id = cart.Id,
            CustomerId = cart.CustomerId,
            CreatedDate = cart.CreatedDate,
            UpdatedDate = cart.UpdatedDate,
            Total = items.Sum(item => item.LineTotal),
            Items = items
        };
    }
}
