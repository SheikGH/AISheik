using ECommerce.Domain.Entities;
using ECommerce.Domain.Exceptions;
using FluentAssertions;

namespace ECommerce.Domain.UnitTests;

public class CartTests
{
    [Fact]
    public void AddOrIncrease_adds_new_line_and_increases_existing()
    {
        var cart = CreateCart();
        var product = CreateProduct(id: 1, stock: 10);

        cart.AddOrIncrease(product, 2);
        cart.AddOrIncrease(product, 1);

        cart.Items.Should().ContainSingle();
        cart.Items.First().Quantity.Should().Be(3);
    }

    [Fact]
    public void AddOrIncrease_throws_when_over_stock()
    {
        var cart = CreateCart();
        var product = CreateProduct(id: 1, stock: 2);

        var act = () => cart.AddOrIncrease(product, 3);

        act.Should().Throw<ConflictException>();
    }

    [Fact]
    public void AddOrIncrease_throws_for_inactive_product()
    {
        var cart = CreateCart();
        var product = CreateProduct(id: 1, stock: 5, isActive: false);

        var act = () => cart.AddOrIncrease(product, 1);

        act.Should().Throw<ConflictException>();
    }

    [Fact]
    public void Remove_deletes_cart_line()
    {
        var cart = CreateCart();
        var product = CreateProduct(id: 1, stock: 5);
        cart.AddOrIncrease(product, 1);

        cart.Remove(product.Id);

        cart.Items.Should().BeEmpty();
    }

    [Fact]
    public void Remove_throws_when_product_missing()
    {
        var cart = CreateCart();

        var act = () => cart.Remove(99);

        act.Should().Throw<NotFoundException>();
    }

    private static Cart CreateCart() => new()
    {
        CustomerId = Guid.NewGuid(),
        CreatedDate = DateTime.UtcNow
    };

    private static Product CreateProduct(int id, int stock, bool isActive = true) => new()
    {
        Id = id,
        Name = "Laptop",
        Price = 2500m,
        StockQuantity = stock,
        CategoryId = 1,
        IsActive = isActive,
        CreatedDate = DateTime.UtcNow
    };
}
