using ECommerce.Domain.Entities;
using ECommerce.Domain.Enums;
using ECommerce.Domain.Exceptions;
using FluentAssertions;

namespace ECommerce.Domain.UnitTests;

public class OrderTests
{
    [Fact]
    public void Place_creates_pending_order_decrements_stock_and_clears_cart()
    {
        var product = CreateProduct(id: 1, stock: 10, price: 100m);
        var cart = CreateCart(product, quantity: 2);

        var order = Order.Place(cart);

        order.Status.Should().Be(OrderStatus.Pending);
        order.Total.Should().Be(200m);
        order.Items.Should().ContainSingle();
        order.Items.First().ProductName.Should().Be("Laptop");
        product.StockQuantity.Should().Be(8);
        cart.Items.Should().BeEmpty();
    }

    [Fact]
    public void Place_throws_for_empty_cart()
    {
        var cart = new Cart
        {
            CustomerId = Guid.NewGuid(),
            CreatedDate = DateTime.UtcNow
        };

        var act = () => Order.Place(cart);

        act.Should().Throw<ConflictException>();
    }

    [Fact]
    public void ChangeStatus_follows_happy_path()
    {
        var order = CreatePendingOrder();

        order.ChangeStatus(OrderStatus.Processing, new Dictionary<int, Product>());
        order.ChangeStatus(OrderStatus.Shipped, new Dictionary<int, Product>());
        order.ChangeStatus(OrderStatus.Delivered, new Dictionary<int, Product>());

        order.Status.Should().Be(OrderStatus.Delivered);
    }

    [Fact]
    public void ChangeStatus_rejects_invalid_jump()
    {
        var order = CreatePendingOrder();

        var act = () => order.ChangeStatus(OrderStatus.Delivered, new Dictionary<int, Product>());

        act.Should().Throw<ConflictException>();
    }

    [Fact]
    public void Cancel_from_processing_restores_stock()
    {
        var product = CreateProduct(id: 1, stock: 8, price: 100m);
        var order = CreatePendingOrder(productId: 1, quantity: 2, unitPrice: 100m);
        order.ChangeStatus(OrderStatus.Processing, new Dictionary<int, Product>());

        order.ChangeStatus(OrderStatus.Cancelled, new Dictionary<int, Product>
        {
            [product.Id] = product
        });

        order.Status.Should().Be(OrderStatus.Cancelled);
        product.StockQuantity.Should().Be(10);
    }

    [Fact]
    public void Cancel_from_shipped_is_rejected()
    {
        var order = CreatePendingOrder();
        order.ChangeStatus(OrderStatus.Processing, new Dictionary<int, Product>());
        order.ChangeStatus(OrderStatus.Shipped, new Dictionary<int, Product>());

        var act = () => order.ChangeStatus(OrderStatus.Cancelled, new Dictionary<int, Product>());

        act.Should().Throw<ConflictException>();
    }

    private static Cart CreateCart(Product product, int quantity)
    {
        var cart = new Cart
        {
            CustomerId = Guid.NewGuid(),
            CreatedDate = DateTime.UtcNow
        };
        cart.AddOrIncrease(product, quantity);
        return cart;
    }

    private static Order CreatePendingOrder(int productId = 1, int quantity = 1, decimal unitPrice = 10m) => new()
    {
        CustomerId = Guid.NewGuid(),
        OrderDate = DateTime.UtcNow,
        Status = OrderStatus.Pending,
        Subtotal = unitPrice * quantity,
        Total = unitPrice * quantity,
        Items =
        [
            new OrderItem
            {
                ProductId = productId,
                ProductName = "Laptop",
                UnitPrice = unitPrice,
                Quantity = quantity,
                LineTotal = unitPrice * quantity
            }
        ]
    };

    private static Product CreateProduct(int id, int stock, decimal price) => new()
    {
        Id = id,
        Name = "Laptop",
        Price = price,
        StockQuantity = stock,
        CategoryId = 1,
        IsActive = true,
        CreatedDate = DateTime.UtcNow
    };
}
