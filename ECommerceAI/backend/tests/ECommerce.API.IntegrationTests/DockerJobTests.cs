using System.Text.Json;
using ECommerce.API.Deployment;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

public class DockerJobTests
{
    [Fact]
    public void Migrate_connection_must_be_the_migrator_login_on_the_docker_database()
    {
        var migrator = () => DeploymentSecretGuard.ThrowIfMigratorConnection(Connection("ecommerce_migrator"));
        var runtimeLogin = () => DeploymentSecretGuard.ThrowIfMigratorConnection(Connection("ecommerce_app"));
        var developmentDatabase = () => DeploymentSecretGuard.ThrowIfMigratorConnection(
            Connection("ecommerce_migrator").Replace("ECommerceAI_Docker", "ECommerceAI"));

        migrator.Should().NotThrow();
        runtimeLogin.Should().Throw<InvalidOperationException>().WithMessage("*ecommerce_migrator*");
        developmentDatabase.Should().Throw<InvalidOperationException>().WithMessage("*ECommerceAI_Docker*");
    }

    [Fact]
    public void Admin_bootstrap_requires_a_new_password_and_the_runtime_login()
    {
        var ready = () => DeploymentSecretGuard.ThrowIfBootstrapAdmin(
            "admin@shop.example",
            "New-Admin-Password-1",
            Connection("ecommerce_app"));
        var missingPassword = () => DeploymentSecretGuard.ThrowIfBootstrapAdmin(
            "admin@shop.example",
            "",
            Connection("ecommerce_app"));
        var retiredPassword = () => DeploymentSecretGuard.ThrowIfBootstrapAdmin(
            "admin@shop.example",
            ReadDevelopmentAdminPassword(),
            Connection("ecommerce_app"));
        var migratorLogin = () => DeploymentSecretGuard.ThrowIfBootstrapAdmin(
            "admin@shop.example",
            "New-Admin-Password-1",
            Connection("ecommerce_migrator"));

        ready.Should().NotThrow();
        missingPassword.Should().Throw<InvalidOperationException>().WithMessage("*SeedAdmin:Password is required*");
        retiredPassword.Should().Throw<InvalidOperationException>().WithMessage("*retired Development secret*");
        migratorLogin.Should().Throw<InvalidOperationException>().WithMessage("*ecommerce_app*");
    }

    [Fact]
    public void Admin_bootstrap_source_does_not_call_the_demo_seeder()
    {
        var source = File.ReadAllText(FindRepoFile("backend/src/ECommerce.API/Deployment/DockerJobs.cs"));

        source.Should().NotContain("DemoCustomerDataSeeder");
        source.Should().NotContain("SeedUser");
    }

    [Fact]
    public void Development_startup_still_owns_migrate_and_both_seeders()
    {
        var source = File.ReadAllText(FindRepoFile("backend/src/ECommerce.API/Program.cs"));

        source.Should().Contain("if (app.Environment.IsDevelopment())");
        source.Should().Contain("MigrateAsync()");
        source.Should().Contain("IdentityDataSeeder.SeedAsync");
        source.Should().Contain("DemoCustomerDataSeeder.SeedAsync");
    }

    private static string Connection(string userId) =>
        $"Server=host.docker.internal,14333;Database=ECommerceAI_Docker;User Id={userId};Password=runtime-password-value;Encrypt=True;TrustServerCertificate=True";

    private static string ReadDevelopmentAdminPassword()
    {
        using var document = JsonDocument.Parse(File.ReadAllText(
            FindRepoFile("backend/src/ECommerce.API/appsettings.Development.json")));
        return document.RootElement.GetProperty("SeedAdmin").GetProperty("Password").GetString()!;
    }

    private static string FindRepoFile(string relativePath)
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null)
        {
            var candidate = Path.Combine(directory.FullName, relativePath);
            if (File.Exists(candidate))
                return candidate;

            directory = directory.Parent;
        }

        throw new FileNotFoundException(relativePath);
    }
}
