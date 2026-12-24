using System.Security.Cryptography;
using ECommerce.Infrastructure;
using ECommerce.Infrastructure.Identity;
using ECommerce.Infrastructure.Persistence;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace ECommerce.API.Deployment;

/// <summary>
/// One-shot Compose commands. They exit before the API starts listening.
/// Migrate uses ecommerce_migrator. Admin bootstrap uses ecommerce_app and does not seed a demo customer.
/// </summary>
public static class DockerJobs
{
    public const string MigrateArgument = "--migrate-docker";
    public const string BootstrapArgument = "--bootstrap-admin";

    public static bool IsOneShot(string[] args) =>
        args.Contains(MigrateArgument, StringComparer.Ordinal) || args.Contains(BootstrapArgument, StringComparer.Ordinal);

    public static async Task RunAsync(string[] args, IConfiguration configuration)
    {
        var migrate = args.Contains(MigrateArgument, StringComparer.Ordinal);
        var bootstrap = args.Contains(BootstrapArgument, StringComparer.Ordinal);
        if (migrate && bootstrap)
            throw new InvalidOperationException("Choose one Docker job, migrate or admin bootstrap.");

        if (migrate)
        {
            await MigrateAsync(configuration);
            return;
        }

        await BootstrapAdminAsync(configuration);
    }

    private static async Task MigrateAsync(IConfiguration configuration)
    {
        var connectionString = configuration.GetConnectionString("DefaultConnection");
        DeploymentSecretGuard.ThrowIfMigratorConnection(connectionString);

        var services = new ServiceCollection();
        AddQuietLogging(services);
        services.AddDbContext<ECommerceDbContext>(options =>
            options.UseSqlServer(connectionString, sql =>
                sql.MigrationsAssembly(typeof(ECommerceDbContext).Assembly.GetName().Name)));

        await using var provider = services.BuildServiceProvider();
        await using var scope = provider.CreateAsyncScope();
        var database = scope.ServiceProvider.GetRequiredService<ECommerceDbContext>();
        await database.Database.MigrateAsync();
    }

    private static async Task BootstrapAdminAsync(IConfiguration configuration)
    {
        var connectionString = configuration.GetConnectionString("DefaultConnection");
        var email = configuration["SeedAdmin:Email"];
        var password = configuration["SeedAdmin:Password"];
        var fullName = configuration["SeedAdmin:FullName"];
        if (string.IsNullOrWhiteSpace(fullName))
            fullName = "Store Admin";

        DeploymentSecretGuard.ThrowIfBootstrapAdmin(email, password, connectionString);

        var bootstrapConfiguration = new ConfigurationBuilder()
            .AddInMemoryCollection(new Dictionary<string, string?>
            {
                ["ConnectionStrings:DefaultConnection"] = connectionString,
                ["Jwt:Issuer"] = "ECommerceAI",
                ["Jwt:Audience"] = "ECommerceAI.Clients",
                ["Jwt:Key"] = EphemeralKey(),
                ["Jwt:ExpiryMinutes"] = "5",
                ["InternalAiJwt:Issuer"] = "ECommerceAI.Backend",
                ["InternalAiJwt:Audience"] = "ECommerceAI.AiService",
                ["InternalAiJwt:Key"] = EphemeralKey(),
                ["InternalAiJwt:ExpiryMinutes"] = "5",
                ["AiService:BaseUrl"] = "http://127.0.0.1:9",
                ["AiService:TimeoutSeconds"] = "5",
                ["SeedAdmin:Email"] = email,
                ["SeedAdmin:Password"] = password,
                ["SeedAdmin:FullName"] = fullName
            })
            .Build();

        var services = new ServiceCollection();
        services.AddSingleton<IConfiguration>(bootstrapConfiguration);
        AddQuietLogging(services);
        services.AddInfrastructure(bootstrapConfiguration);

        await using var provider = services.BuildServiceProvider();
        await IdentityDataSeeder.SeedAsync(provider);
    }

    private static void AddQuietLogging(IServiceCollection services)
    {
        services.AddLogging(logging =>
        {
            logging.AddConsole();
            logging.SetMinimumLevel(LogLevel.Information);
            logging.AddFilter("Microsoft.EntityFrameworkCore.Database.Command", LogLevel.Warning);
        });
    }

    private static string EphemeralKey() => Convert.ToHexString(RandomNumberGenerator.GetBytes(32));
}
