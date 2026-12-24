using ECommerce.Application.Features.Cart.Commands.AddCartItem;
using FluentAssertions;

namespace ECommerce.Application.UnitTests;

public class AddCartItemCommandValidatorTests
{
    private readonly AddCartItemCommandValidator _validator = new();

    [Fact]
    public async Task Missing_customer_fails()
    {
        var result = await _validator.ValidateAsync(new AddCartItemCommand
        {
            CustomerId = Guid.Empty,
            ProductId = 1,
            Quantity = 1
        });

        result.IsValid.Should().BeFalse();
    }

    [Fact]
    public async Task Valid_command_passes()
    {
        var result = await _validator.ValidateAsync(new AddCartItemCommand
        {
            CustomerId = Guid.NewGuid(),
            ProductId = 1,
            Quantity = 2
        });

        result.IsValid.Should().BeTrue();
    }
}
