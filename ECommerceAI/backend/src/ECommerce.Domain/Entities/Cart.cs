using ECommerce.Domain.Exceptions;

namespace ECommerce.Domain.Entities;

public class Cart
{
    public int Id { get; set; }

    public Guid CustomerId { get; set; }

    public DateTime CreatedDate { get; set; }

    public DateTime? UpdatedDate { get; set; }

    public ICollection<CartItem> Items { get; set; } = new List<CartItem>();

    public CartItem AddOrIncrease(Product product, int quantity)
    {
        EnsurePurchasable(product, quantity);

        var item = Items.FirstOrDefault(cartItem => cartItem.ProductId == product.Id);
        var resultingQuantity = (item?.Quantity ?? 0) + quantity;

        if (resultingQuantity > product.StockQuantity)
            throw new ConflictException($"Insufficient stock for '{product.Name}'. Available: {product.StockQuantity}.");

        if (item is null)
        {
            item = new CartItem
            {
                ProductId = product.Id,
                Quantity = quantity,
                Product = product
            };
            Items.Add(item);
        }
        else
        {
            item.Quantity = resultingQuantity;
        }

        UpdatedDate = DateTime.UtcNow;
        return item;
    }

    public void SetQuantity(Product product, int quantity)
    {
        EnsurePurchasable(product, quantity);

        if (quantity > product.StockQuantity)
            throw new ConflictException($"Insufficient stock for '{product.Name}'. Available: {product.StockQuantity}.");

        var item = Items.FirstOrDefault(cartItem => cartItem.ProductId == product.Id)
            ?? throw new NotFoundException($"Product {product.Id} is not in the cart.");

        item.Quantity = quantity;
        UpdatedDate = DateTime.UtcNow;
    }

    public void Remove(int productId)
    {
        var item = Items.FirstOrDefault(cartItem => cartItem.ProductId == productId)
            ?? throw new NotFoundException($"Product {productId} is not in the cart.");

        Items.Remove(item);
        UpdatedDate = DateTime.UtcNow;
    }

    public void Clear()
    {
        if (Items.Count == 0)
            return;

        Items.Clear();
        UpdatedDate = DateTime.UtcNow;
    }

    private static void EnsurePurchasable(Product product, int quantity)
    {
        if (quantity <= 0)
            throw new ConflictException("Quantity must be at least 1.");

        if (!product.IsActive)
            throw new ConflictException($"Product '{product.Name}' is not available.");
    }
}
