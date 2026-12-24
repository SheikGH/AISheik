using ECommerce.Domain.Constants;
using Microsoft.AspNetCore.Identity;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace ECommerce.Infrastructure.Identity;

public static class IdentityDataSeeder
{
    public static async Task SeedAsync(IServiceProvider services, CancellationToken cancellationToken = default)
    {
        await using var scope = services.CreateAsyncScope();
        var roleManager = scope.ServiceProvider.GetRequiredService<RoleManager<IdentityRole<Guid>>>();
        var userManager = scope.ServiceProvider.GetRequiredService<UserManager<ApplicationUser>>();
        var configuration = scope.ServiceProvider.GetRequiredService<IConfiguration>();
        var logger = scope.ServiceProvider.GetRequiredService<ILoggerFactory>().CreateLogger("IdentityDataSeeder");

        foreach (var roleName in AppRoles.All)
        {
            if (!await roleManager.RoleExistsAsync(roleName))
            {
                var created = await roleManager.CreateAsync(new IdentityRole<Guid>(roleName)
                {
                    Id = Guid.NewGuid()
                });

                if (!created.Succeeded)
                {
                    var message = string.Join(" ", created.Errors.Select(error => error.Description));
                    throw new InvalidOperationException($"Failed to create role '{roleName}': {message}");
                }
            }
        }

        var adminEmail = configuration["SeedAdmin:Email"] ?? "admin@ecommerce.ai";
        var adminPassword = configuration["SeedAdmin:Password"] ?? "Admin123!";
        var adminFullName = configuration["SeedAdmin:FullName"] ?? "Store Admin";

        var admin = await userManager.FindByEmailAsync(adminEmail);
        if (admin is null)
        {
            admin = new ApplicationUser
            {
                Id = Guid.NewGuid(),
                UserName = adminEmail,
                Email = adminEmail,
                FullName = adminFullName,
                EmailConfirmed = true,
                CreatedDate = DateTime.UtcNow
            };

            var createResult = await userManager.CreateAsync(admin, adminPassword);
            if (!createResult.Succeeded)
            {
                var message = string.Join(" ", createResult.Errors.Select(error => error.Description));
                throw new InvalidOperationException($"Failed to create seed admin: {message}");
            }

            logger.LogInformation("Seeded admin user {Email}", adminEmail);
        }

        if (!await userManager.IsInRoleAsync(admin, AppRoles.Admin))
        {
            var roleResult = await userManager.AddToRoleAsync(admin, AppRoles.Admin);
            if (!roleResult.Succeeded)
            {
                var message = string.Join(" ", roleResult.Errors.Select(error => error.Description));
                throw new InvalidOperationException($"Failed to assign Admin role: {message}");
            }
        }

        var usersWithoutRoles = userManager.Users.ToList();
        foreach (var user in usersWithoutRoles)
        {
            var roles = await userManager.GetRolesAsync(user);
            if (roles.Count == 0)
            {
                await userManager.AddToRoleAsync(user, AppRoles.User);
            }
        }
    }
}
