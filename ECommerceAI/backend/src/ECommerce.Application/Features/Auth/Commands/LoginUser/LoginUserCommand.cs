using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Constants;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Auth.Commands.LoginUser;

public record LoginUserCommand : IRequest<AuthResponseDto>
{
    public string Email { get; init; } = string.Empty;

    public string Password { get; init; } = string.Empty;
}

public sealed class LoginUserCommandValidator : AbstractValidator<LoginUserCommand>
{
    public LoginUserCommandValidator()
    {
        RuleFor(command => command.Email)
            .NotEmpty()
            .EmailAddress()
            .MaximumLength(FieldLengths.Email);

        RuleFor(command => command.Password)
            .NotEmpty()
            .MaximumLength(FieldLengths.PasswordMax);
    }
}

public sealed class LoginUserCommandHandler : IRequestHandler<LoginUserCommand, AuthResponseDto>
{
    private readonly IIdentityService _identityService;
    private readonly IJwtTokenService _jwtTokenService;

    public LoginUserCommandHandler(IIdentityService identityService, IJwtTokenService jwtTokenService)
    {
        _identityService = identityService;
        _jwtTokenService = jwtTokenService;
    }

    public async Task<AuthResponseDto> Handle(LoginUserCommand request, CancellationToken cancellationToken)
    {
        var user = await _identityService.ValidateCredentialsAsync(
            request.Email,
            request.Password,
            cancellationToken);

        var token = _jwtTokenService.CreateToken(user.UserId, user.Email, user.FullName, user.Roles);

        return new AuthResponseDto
        {
            UserId = user.UserId,
            Email = user.Email,
            FullName = user.FullName,
            Roles = user.Roles,
            Token = token.Token,
            ExpiresAtUtc = token.ExpiresAtUtc
        };
    }
}
