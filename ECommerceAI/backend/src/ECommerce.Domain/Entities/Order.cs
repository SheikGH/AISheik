using ECommerce.Domain.Enums;
using ECommerce.Domain.Exceptions;

namespace ECommerce.Domain.Entities;

public class Order
{
    public int Id { get; set; }

    public Guid CustomerId { get; set; }

    public DateTime OrderDate { get; set; }

    public OrderStatus Status { get; set; }

    public decimal Subtotal { get; set; }

    public decimal Total { get; set; }

    public ICollection<OrderItem> Items { get; set; } = new List<OrderItem>();

    public static Order Place(Cart cart)
    {
        if (cart.Items.Count == 0)
            throw new ConflictException("The cart is empty.");

        var lines = cart.Items.ToList();

        foreach (var cartItem in lines)
        {
            var product = cartItem.Product
                ?? throw new NotFoundException($"Product {cartItem.ProductId} was not found.");

            if (!product.IsActive)
                throw new ConflictException($"Product '{product.Name}' is not available.");

            if (cartItem.Quantity <= 0)
                throw new ConflictException("Quantity must be at least 1.");

            if (cartItem.Quantity > product.StockQuantity)
                throw new ConflictException($"Insufficient stock for '{product.Name}'. Available: {product.StockQuantity}.");
        }

        var order = new Order
        {
            CustomerId = cart.CustomerId,
            OrderDate = DateTime.UtcNow,
            Status = OrderStatus.Pending
        };

        foreach (var cartItem in lines)
        {
            var product = cartItem.Product!;
            product.DecreaseStock(cartItem.Quantity);

            order.Items.Add(new OrderItem
            {
                ProductId = product.Id,
                ProductName = product.Name,
                UnitPrice = product.Price,
                Quantity = cartItem.Quantity,
                LineTotal = product.Price * cartItem.Quantity
            });
        }

        order.Subtotal = order.Items.Sum(item => item.LineTotal);
        order.Total = order.Subtotal;
        cart.Clear();
        return order;
    }

    public void ChangeStatus(OrderStatus newStatus, IReadOnlyDictionary<int, Product> products)
    {
        if (Status == newStatus)
            return;

        if (newStatus == OrderStatus.Cancelled)
        {
            Cancel(products);
            return;
        }

        var allowed = Status switch
        {
            OrderStatus.Pending => new[] { OrderStatus.Processing },
            OrderStatus.Processing => new[] { OrderStatus.Shipped },
            OrderStatus.Shipped => new[] { OrderStatus.Delivered },
            _ => Array.Empty<OrderStatus>()
        };

        if (!allowed.Contains(newStatus))
            throw new ConflictException($"Cannot change order status from {Status} to {newStatus}.");

        Status = newStatus;
    }

    private void Cancel(IReadOnlyDictionary<int, Product> products)
    {
        if (Status is not (OrderStatus.Pending or OrderStatus.Processing))
            throw new ConflictException($"Cannot cancel an order with status {Status}.");

        foreach (var item in Items)
        {
            if (!products.TryGetValue(item.ProductId, out var product))
                throw new NotFoundException($"Product {item.ProductId} was not found.");

            product.IncreaseStock(item.Quantity);
        }

        Status = OrderStatus.Cancelled;
    }
}
