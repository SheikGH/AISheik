using System.Text.Json;
using ECommerce.API.Deployment;
using FluentAssertions;
using Microsoft.Extensions.Configuration;

namespace ECommerce.API.IntegrationTests;

public class DeploymentSecretGuardTests
{
    [Fact]
    public void Development_keeps_the_windows_connection_and_retired_keys()
    {
        var development = ReadDevelopmentSettings();

        var act = () => DeploymentSecretGuard.ThrowIfUnsafe(Config(
            ("ConnectionStrings:DefaultConnection", development.ConnectionString),
            ("Jwt:Key", development.BrowserKey),
            ("InternalAiJwt:Key", development.InternalKey),
            ("SeedAdmin:Password", development.AdminPassword)),
            "Development");

        act.Should().NotThrow();
    }

    [Fact]
    public void Production_rejects_a_missing_connection_string()
    {
        var act = () => DeploymentSecretGuard.ThrowIfUnsafe(Config(
            ("Jwt:Key", BrowserKey),
            ("InternalAiJwt:Key", InternalKey)),
            "Production");

        act.Should().Throw<InvalidOperationException>()
            .WithMessage("*connection string*");
    }

    [Fact]
    public void Production_rejects_a_placeholder_key()
    {
        var act = () => DeploymentSecretGuard.ThrowIfUnsafe(ValidConfig(
            browserKey: "CHANGE_ME_MIN_32_CHARS_PRODUCTION_BROWSER"),
            "Production");

        act.Should().Throw<InvalidOperationException>()
            .WithMessage("*Jwt:Key is still a placeholder*");
    }

    [Fact]
    public void Production_rejects_reused_jwt_keys()
    {
        var act = () => DeploymentSecretGuard.ThrowIfUnsafe(ValidConfig(
            browserKey: BrowserKey,
            internalKey: BrowserKey),
            "Production");

        act.Should().Throw<InvalidOperationException>()
            .WithMessage("*different secrets*");
    }

    [Fact]
    public void Production_rejects_retired_development_secrets()
    {
        var development = ReadDevelopmentSettings();

        var browser = () => DeploymentSecretGuard.ThrowIfUnsafe(
            ValidConfig(browserKey: development.BrowserKey), "Production");
        var internalKey = () => DeploymentSecretGuard.ThrowIfUnsafe(
            ValidConfig(internalKey: development.InternalKey), "Staging");
        var trusted = () => DeploymentSecretGuard.ThrowIfUnsafe(
            ValidConfig(connectionString: development.ConnectionString), "Production");
        var admin = () => DeploymentSecretGuard.ThrowIfUnsafe(
            ValidConfig(adminPassword: development.AdminPassword), "Production");

        browser.Should().Throw<InvalidOperationException>().WithMessage("*retired Development secret*");
        internalKey.Should().Throw<InvalidOperationException>().WithMessage("*retired Development secret*");
        trusted.Should().Throw<InvalidOperationException>().WithMessage("*ecommerce_app*");
        admin.Should().Throw<InvalidOperationException>().WithMessage("*SeedAdmin:Password*");
    }

    [Fact]
    public void Production_rejects_the_migrator_login_and_the_development_database()
    {
        var migrator = () => DeploymentSecretGuard.ThrowIfUnsafe(ValidConfig(
            connectionString: RuntimeConnection("ecommerce_migrator")),
            "Production");
        var developmentDatabase = () => DeploymentSecretGuard.ThrowIfUnsafe(ValidConfig(
            connectionString: RuntimeConnection("ecommerce_app").Replace("ECommerceAI_Docker", "ECommerceAI")),
            "Production");

        migrator.Should().Throw<InvalidOperationException>().WithMessage("*ecommerce_app*");
        developmentDatabase.Should().Throw<InvalidOperationException>().WithMessage("*ECommerceAI_Docker*");
    }

    [Fact]
    public void Staging_accepts_distinct_runtime_secrets()
    {
        var act = () => DeploymentSecretGuard.ThrowIfUnsafe(ValidConfig(), "Staging");

        act.Should().NotThrow();
    }

    private const string BrowserKey = "staging-browser-key-not-a-sample-value-01";
    private const string InternalKey = "staging-internal-key-not-a-sample-value-2";

    private static IConfiguration ValidConfig(
        string? connectionString = null,
        string? browserKey = null,
        string? internalKey = null,
        string? adminPassword = null)
    {
        var values = new List<(string Key, string? Value)>
        {
            ("ConnectionStrings:DefaultConnection", connectionString ?? RuntimeConnection("ecommerce_app")),
            ("Jwt:Key", browserKey ?? BrowserKey),
            ("InternalAiJwt:Key", internalKey ?? InternalKey)
        };
        if (adminPassword is not null)
            values.Add(("SeedAdmin:Password", adminPassword));

        return Config(values.ToArray());
    }

    private static string RuntimeConnection(string userId) =>
        $"Server=host.docker.internal,14333;Database=ECommerceAI_Docker;User Id={userId};Password=runtime-password-value;Encrypt=True;TrustServerCertificate=True";

    private static IConfiguration Config(params (string Key, string? Value)[] values)
    {
        var data = values.ToDictionary(pair => pair.Key, pair => pair.Value);
        return new ConfigurationBuilder().AddInMemoryCollection(data).Build();
    }

    private static DevelopmentSettings ReadDevelopmentSettings()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null
               && !File.Exists(Path.Combine(directory.FullName, "backend", "src", "ECommerce.API", "appsettings.Development.json")))
        {
            directory = directory.Parent;
        }

        directory.Should().NotBeNull();
        var path = Path.Combine(directory!.FullName, "backend", "src", "ECommerce.API", "appsettings.Development.json");
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        var root = document.RootElement;
        return new DevelopmentSettings(
            root.GetProperty("ConnectionStrings").GetProperty("DefaultConnection").GetString()!,
            root.GetProperty("Jwt").GetProperty("Key").GetString()!,
            root.GetProperty("InternalAiJwt").GetProperty("Key").GetString()!,
            root.GetProperty("SeedAdmin").GetProperty("Password").GetString()!);
    }

    private sealed record DevelopmentSettings(
        string ConnectionString,
        string BrowserKey,
        string InternalKey,
        string AdminPassword);
}
