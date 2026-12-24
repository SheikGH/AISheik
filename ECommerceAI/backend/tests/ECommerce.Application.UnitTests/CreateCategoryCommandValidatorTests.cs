using ECommerce.Application.Features.Categories.Commands.CreateCategory;
using FluentAssertions;

namespace ECommerce.Application.UnitTests;

public class CreateCategoryCommandValidatorTests
{
    private readonly CreateCategoryCommandValidator _validator = new();

    [Fact]
    public async Task Empty_name_fails()
    {
        var result = await _validator.ValidateAsync(new CreateCategoryCommand
        {
            Name = string.Empty
        });

        result.IsValid.Should().BeFalse();
    }

    [Fact]
    public async Task Valid_name_passes()
    {
        var result = await _validator.ValidateAsync(new CreateCategoryCommand
        {
            Name = "Home",
            Description = "Home goods"
        });

        result.IsValid.Should().BeTrue();
    }
}
