using ECommerce.Application.Features.Orders.Commands.UpdateOrderStatus;
using ECommerce.Domain.Enums;
using FluentAssertions;

namespace ECommerce.Application.UnitTests;

public class UpdateOrderStatusCommandValidatorTests
{
    private readonly UpdateOrderStatusCommandValidator _validator = new();

    [Fact]
    public async Task Valid_status_passes()
    {
        var result = await _validator.ValidateAsync(new UpdateOrderStatusCommand
        {
            Id = 1,
            Status = OrderStatus.Processing
        });

        result.IsValid.Should().BeTrue();
    }

    [Fact]
    public async Task Invalid_id_fails()
    {
        var result = await _validator.ValidateAsync(new UpdateOrderStatusCommand
        {
            Id = 0,
            Status = OrderStatus.Processing
        });

        result.IsValid.Should().BeFalse();
    }
}
