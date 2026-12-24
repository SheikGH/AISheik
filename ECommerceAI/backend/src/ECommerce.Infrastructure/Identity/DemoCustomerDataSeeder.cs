using ECommerce.Domain.Constants;
using ECommerce.Domain.Entities;
using ECommerce.Infrastructure.Persistence;
using Microsoft.AspNetCore.Identity;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace ECommerce.Infrastructure.Identity;

/// <summary>
/// Optional SeedUser + sample order(s) for AI “my orders” live demos.
/// Runs only when <c>SeedUser:Email</c> is configured. Idempotent.
/// </summary>
public static class DemoCustomerDataSeeder
{
    public static async Task SeedAsync(IServiceProvider services, CancellationToken cancellationToken = default)
    {
        await using var scope = services.CreateAsyncScope();
        var configuration = scope.ServiceProvider.GetRequiredService<IConfiguration>();
        var logger = scope.ServiceProvider.GetRequiredService<ILoggerFactory>().CreateLogger("DemoCustomerDataSeeder");

        var email = configuration["SeedUser:Email"];
        if (string.IsNullOrWhiteSpace(email))
            return;

        var password = configuration["SeedUser:Password"] ?? "User123!";
        var fullName = configuration["SeedUser:FullName"] ?? "Demo Customer";

        var userManager = scope.ServiceProvider.GetRequiredService<UserManager<ApplicationUser>>();
        var db = scope.ServiceProvider.GetRequiredService<ECommerceDbContext>();

        var user = await userManager.FindByEmailAsync(email);
        if (user is null)
        {
            user = new ApplicationUser
            {
                Id = Guid.NewGuid(),
                UserName = email,
                Email = email,
                FullName = fullName,
                EmailConfirmed = true,
                CreatedDate = DateTime.UtcNow
            };

            var createResult = await userManager.CreateAsync(user, password);
            if (!createResult.Succeeded)
            {
                var message = string.Join(" ", createResult.Errors.Select(error => error.Description));
                throw new InvalidOperationException($"Failed to create seed user: {message}");
            }

            logger.LogInformation("Seeded demo user {Email}", email);
        }

        if (!await userManager.IsInRoleAsync(user, AppRoles.User))
        {
            var roleResult = await userManager.AddToRoleAsync(user, AppRoles.User);
            if (!roleResult.Succeeded)
            {
                var message = string.Join(" ", roleResult.Errors.Select(error => error.Description));
                throw new InvalidOperationException($"Failed to assign User role to seed user: {message}");
            }
        }

        var hasOrders = await db.Orders.AnyAsync(order => order.CustomerId == user.Id, cancellationToken);
        if (hasOrders)
            return;

        var product = await db.Products
            .FirstOrDefaultAsync(item => item.Id == 1 && item.IsActive, cancellationToken);

        if (product is null)
        {
            logger.LogWarning("Skipping demo order seed: product Id=1 was not found or inactive.");
            return;
        }

        var cart = await db.Carts
            .Include(item => item.Items)
            .ThenInclude(item => item.Product)
            .FirstOrDefaultAsync(item => item.CustomerId == user.Id, cancellationToken);

        if (cart is null)
        {
            cart = new Cart
            {
                CustomerId = user.Id,
                CreatedDate = DateTime.UtcNow
            };
            db.Carts.Add(cart);
        }

        // Ensure Product navigation is set for Order.Place.
        product = await db.Products.FirstAsync(item => item.Id == product.Id, cancellationToken);
        cart.AddOrIncrease(product, quantity: 1);

        var order = Order.Place(cart);
        db.Orders.Add(order);
        await db.SaveChangesAsync(cancellationToken);

        logger.LogInformation(
            "Seeded demo order {OrderId} for user {Email}",
            order.Id,
            email);
    }
}
