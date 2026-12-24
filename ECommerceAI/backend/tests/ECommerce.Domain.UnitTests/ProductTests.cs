using ECommerce.Domain.Entities;
using ECommerce.Domain.Exceptions;
using FluentAssertions;

namespace ECommerce.Domain.UnitTests;

public class ProductTests
{
    [Fact]
    public void DecreaseStock_reduces_available_quantity()
    {
        var product = CreateProduct(stock: 10);

        product.DecreaseStock(3);

        product.StockQuantity.Should().Be(7);
        product.UpdatedDate.Should().NotBeNull();
    }

    [Fact]
    public void DecreaseStock_throws_when_insufficient()
    {
        var product = CreateProduct(stock: 2);

        var act = () => product.DecreaseStock(3);

        act.Should().Throw<ConflictException>();
    }

    [Fact]
    public void Deactivate_marks_product_inactive()
    {
        var product = CreateProduct(stock: 5);

        product.Deactivate();

        product.IsActive.Should().BeFalse();
    }

    private static Product CreateProduct(int stock) => new()
    {
        Id = 1,
        Name = "Laptop",
        Price = 2500m,
        StockQuantity = stock,
        CategoryId = 1,
        IsActive = true,
        CreatedDate = DateTime.UtcNow
    };
}
