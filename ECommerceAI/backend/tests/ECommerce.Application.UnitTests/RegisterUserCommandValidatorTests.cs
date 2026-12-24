using ECommerce.Application.Features.Auth.Commands.RegisterUser;
using FluentAssertions;

namespace ECommerce.Application.UnitTests;

public class RegisterUserCommandValidatorTests
{
    private readonly RegisterUserCommandValidator _validator = new();

    [Fact]
    public async Task Valid_command_passes()
    {
        var result = await _validator.ValidateAsync(new RegisterUserCommand
        {
            Email = "user@example.com",
            Password = "Password1",
            FullName = "Test User"
        });

        result.IsValid.Should().BeTrue();
    }

    [Fact]
    public async Task Invalid_command_fails()
    {
        var result = await _validator.ValidateAsync(new RegisterUserCommand
        {
            Email = "bad",
            Password = "short",
            FullName = ""
        });

        result.IsValid.Should().BeFalse();
    }
}
