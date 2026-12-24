using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Constants;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Auth.Commands.RegisterUser;

public record RegisterUserCommand : IRequest<AuthResponseDto>
{
    public string Email { get; init; } = string.Empty;

    public string Password { get; init; } = string.Empty;

    public string FullName { get; init; } = string.Empty;
}

public sealed class RegisterUserCommandValidator : AbstractValidator<RegisterUserCommand>
{
    public RegisterUserCommandValidator()
    {
        RuleFor(command => command.Email)
            .NotEmpty()
            .EmailAddress()
            .MaximumLength(FieldLengths.Email);

        RuleFor(command => command.Password)
            .NotEmpty()
            .MinimumLength(FieldLengths.PasswordMin)
            .MaximumLength(FieldLengths.PasswordMax);

        RuleFor(command => command.FullName)
            .NotEmpty()
            .MaximumLength(FieldLengths.FullName);
    }
}

public sealed class RegisterUserCommandHandler : IRequestHandler<RegisterUserCommand, AuthResponseDto>
{
    private readonly IIdentityService _identityService;
    private readonly IJwtTokenService _jwtTokenService;

    public RegisterUserCommandHandler(IIdentityService identityService, IJwtTokenService jwtTokenService)
    {
        _identityService = identityService;
        _jwtTokenService = jwtTokenService;
    }

    public async Task<AuthResponseDto> Handle(RegisterUserCommand request, CancellationToken cancellationToken)
    {
        var user = await _identityService.RegisterAsync(
            request.Email,
            request.Password,
            request.FullName,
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
