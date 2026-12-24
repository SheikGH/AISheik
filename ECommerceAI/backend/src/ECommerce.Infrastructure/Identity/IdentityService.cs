using ECommerce.Application.Abstractions;
using ECommerce.Domain.Constants;
using ECommerce.Domain.Exceptions;
using Microsoft.AspNetCore.Identity;

namespace ECommerce.Infrastructure.Identity;

public class IdentityService : IIdentityService
{
    private readonly UserManager<ApplicationUser> _userManager;
    private readonly RoleManager<IdentityRole<Guid>> _roleManager;

    public IdentityService(
        UserManager<ApplicationUser> userManager,
        RoleManager<IdentityRole<Guid>> roleManager)
    {
        _userManager = userManager;
        _roleManager = roleManager;
    }

    public async Task<(Guid UserId, string Email, string FullName, IReadOnlyList<string> Roles)> RegisterAsync(
        string email,
        string password,
        string fullName,
        CancellationToken cancellationToken = default)
    {
        var normalizedEmail = email.Trim();
        var existing = await _userManager.FindByEmailAsync(normalizedEmail);
        if (existing is not null)
            throw new ConflictException("An account with this email already exists.");

        await EnsureRoleExistsAsync(AppRoles.User);

        var user = new ApplicationUser
        {
            Id = Guid.NewGuid(),
            UserName = normalizedEmail,
            Email = normalizedEmail,
            FullName = fullName.Trim(),
            CreatedDate = DateTime.UtcNow,
            EmailConfirmed = true
        };

        var result = await _userManager.CreateAsync(user, password);
        if (!result.Succeeded)
        {
            var message = string.Join(" ", result.Errors.Select(error => error.Description));
            throw new ConflictException(message);
        }

        var roleResult = await _userManager.AddToRoleAsync(user, AppRoles.User);
        if (!roleResult.Succeeded)
        {
            var message = string.Join(" ", roleResult.Errors.Select(error => error.Description));
            throw new ConflictException(message);
        }

        var roles = await _userManager.GetRolesAsync(user);
        return (user.Id, user.Email!, user.FullName, roles.ToList());
    }

    public async Task<(Guid UserId, string Email, string FullName, IReadOnlyList<string> Roles)> ValidateCredentialsAsync(
        string email,
        string password,
        CancellationToken cancellationToken = default)
    {
        var user = await _userManager.FindByEmailAsync(email.Trim());
        if (user is null)
            throw new UnauthorizedException("Invalid email or password.");

        var valid = await _userManager.CheckPasswordAsync(user, password);
        if (!valid)
            throw new UnauthorizedException("Invalid email or password.");

        var roles = await _userManager.GetRolesAsync(user);
        if (roles.Count == 0)
        {
            await EnsureRoleExistsAsync(AppRoles.User);
            await _userManager.AddToRoleAsync(user, AppRoles.User);
            roles = await _userManager.GetRolesAsync(user);
        }

        return (user.Id, user.Email!, user.FullName, roles.ToList());
    }

    private async Task EnsureRoleExistsAsync(string roleName)
    {
        if (await _roleManager.RoleExistsAsync(roleName))
            return;

        var created = await _roleManager.CreateAsync(new IdentityRole<Guid>(roleName)
        {
            Id = Guid.NewGuid()
        });

        if (!created.Succeeded)
        {
            var message = string.Join(" ", created.Errors.Select(error => error.Description));
            throw new ConflictException($"Unable to create role '{roleName}': {message}");
        }
    }
}
