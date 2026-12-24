using ECommerce.Application.Features.Products.Commands.CreateProduct;
using FluentAssertions;

namespace ECommerce.Application.UnitTests;

public class CreateProductCommandValidatorTests
{
    private readonly CreateProductCommandValidator _validator = new();

    [Fact]
    public async Task Valid_command_passes()
    {
        var command = new CreateProductCommand
        {
            Name = "Keyboard",
            Description = "Mechanical",
            Price = 79.5m,
            StockQuantity = 10,
            CategoryId = 1,
            ImageUrl = "https://example.com/keyboard.png"
        };

        var result = await _validator.ValidateAsync(command);

        result.IsValid.Should().BeTrue();
    }

    [Fact]
    public async Task Invalid_command_fails()
    {
        var command = new CreateProductCommand
        {
            Name = string.Empty,
            Price = 0,
            StockQuantity = -1,
            CategoryId = 0
        };

        var result = await _validator.ValidateAsync(command);

        result.IsValid.Should().BeFalse();
        result.Errors.Should().NotBeEmpty();
    }
}
