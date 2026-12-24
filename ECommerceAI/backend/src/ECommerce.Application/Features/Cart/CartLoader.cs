using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using CartEntity = ECommerce.Domain.Entities.Cart;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Cart;

internal static class CartLoader
{
    public static async Task<CartEntity?> FindAsync(
        IApplicationDbContext db,
        Guid customerId,
        CancellationToken cancellationToken)
    {
        return await db.Carts
            .Include(cart => cart.Items)
            .ThenInclude(item => item.Product)
            .FirstOrDefaultAsync(cart => cart.CustomerId == customerId, cancellationToken);
    }

    public static async Task<CartEntity> GetOrCreateAsync(
        IApplicationDbContext db,
        Guid customerId,
        CancellationToken cancellationToken)
    {
        var cart = await FindAsync(db, customerId, cancellationToken);

        if (cart is not null)
            return cart;

        cart = new CartEntity
        {
            CustomerId = customerId,
            CreatedDate = DateTime.UtcNow
        };

        db.Carts.Add(cart);
        await db.SaveChangesAsync(cancellationToken);
        return cart;
    }

    public static async Task<CartDto> ToDtoAsync(
        IApplicationDbContext db,
        int cartId,
        CancellationToken cancellationToken)
    {
        var cart = await db.Carts
            .AsNoTracking()
            .Include(item => item.Items)
            .ThenInclude(item => item.Product)
            .FirstAsync(item => item.Id == cartId, cancellationToken);

        return CartMapper.ToDto(cart);
    }
}
