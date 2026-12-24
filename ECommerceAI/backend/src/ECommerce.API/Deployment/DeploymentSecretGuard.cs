using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;

namespace ECommerce.API.Deployment;

/// <summary>
/// Staging and Production refuse missing, placeholder, reused, and retired Development secrets.
/// Development returns without looking at the values.
/// </summary>
public static class DeploymentSecretGuard
{
    // SHA-256 of the retired Development secrets. The plaintext stays in the Development file only.
    private const string RetiredBrowserJwtSha256 = "7fa66aec1ffdde6ac6bc357d6dd32848ade71968b578811996b46402ad24f8b1";
    private const string RetiredInternalJwtSha256 = "75bd8bf589339df279b78755bf16735d44dfeef663f267577feda9b6c3714827";
    private const string RetiredSeedAdminPasswordSha256 = "3eb3fe66b31e3b4d10fa70b5cad49c7112294af6ae4e476a1c405155d45aa121";
    private const string RetiredSeedUserPasswordSha256 = "bc5848f227cc161eb5f68dfe98cb13110a9c843ce69e953a88107d865583d397";

    private static readonly string[] PlaceholderMarkers =
    [
        "change_me",
        "changeme",
        "placeholder",
        "replace_me",
        "your-secret",
        "dev-signing-key",
        "dev-internal-ai-key"
    ];

    private static readonly Regex TrustedConnection = new(
        @"(?i)(?:Trusted_Connection|Integrated Security)\s*=\s*(?:true|yes|sspi)\b",
        RegexOptions.CultureInvariant | RegexOptions.Compiled);

    private static readonly Regex DatabaseName = new(
        @"(?i)(?:Database|Initial Catalog)\s*=\s*([^;]*)",
        RegexOptions.CultureInvariant | RegexOptions.Compiled);

    private static readonly Regex SqlUser = new(
        @"(?i)(?:User Id|User ID|UID)\s*=\s*([^;]*)",
        RegexOptions.CultureInvariant | RegexOptions.Compiled);

    private static readonly Regex SqlPassword = new(
        @"(?i)(?:Password|Pwd)\s*=\s*([^;]*)",
        RegexOptions.CultureInvariant | RegexOptions.Compiled);

    public static void ThrowIfUnsafe(IConfiguration configuration, string environmentName)
    {
        if (!IsDeployedEnvironment(environmentName))
            return;

        var connectionString = configuration.GetConnectionString("DefaultConnection");
        if (string.IsNullOrWhiteSpace(connectionString))
            throw new InvalidOperationException("Staging and Production require a SQL connection string.");

        RejectConnectionString(connectionString);

        var browserKey = RequireSecret(configuration["Jwt:Key"], "Jwt:Key");
        var internalKey = RequireSecret(configuration["InternalAiJwt:Key"], "InternalAiJwt:Key");
        if (string.Equals(browserKey, internalKey, StringComparison.Ordinal))
            throw new InvalidOperationException("Jwt:Key and InternalAiJwt:Key must be different secrets.");

        RejectRetiredPassword(configuration["SeedAdmin:Password"], RetiredSeedAdminPasswordSha256, "SeedAdmin:Password");
        RejectRetiredPassword(configuration["SeedUser:Password"], RetiredSeedUserPasswordSha256, "SeedUser:Password");
    }

    public static void ThrowIfMigratorConnection(string? connectionString)
    {
        RequireDockerLogin(
            connectionString,
            "ecommerce_migrator",
            "The migrate job uses the ecommerce_migrator login on host.docker.internal,14333.",
            "The migrate job must use the ECommerceAI_Docker database.",
            "The migrate job must use the ecommerce_migrator login.");
    }

    public static void ThrowIfBootstrapAdmin(string? email, string? password, string? connectionString)
    {
        RequireDockerLogin(
            connectionString,
            "ecommerce_app",
            "Admin bootstrap uses the ecommerce_app SQL login on host.docker.internal,14333.",
            "Admin bootstrap must use the ECommerceAI_Docker database.",
            "Admin bootstrap must use the ecommerce_app runtime login.");

        if (string.IsNullOrWhiteSpace(email))
            throw new InvalidOperationException("SeedAdmin:Email is required for admin bootstrap.");

        if (string.IsNullOrWhiteSpace(password))
            throw new InvalidOperationException("SeedAdmin:Password is required for admin bootstrap.");

        if (IsPlaceholder(password) || Sha256(password.Trim()) == RetiredSeedAdminPasswordSha256)
            throw new InvalidOperationException("SeedAdmin:Password is a placeholder or a retired Development secret.");
    }

    public static bool IsDeployedEnvironment(string? environmentName) =>
        string.Equals(environmentName, "Staging", StringComparison.OrdinalIgnoreCase)
        || string.Equals(environmentName, "Production", StringComparison.OrdinalIgnoreCase);

    private static void RejectConnectionString(string connectionString)
    {
        RequireDockerLogin(
            connectionString,
            "ecommerce_app",
            "Staging and Production use the ecommerce_app SQL login on host.docker.internal,14333.",
            "Staging and Production must use the ECommerceAI_Docker database.",
            "Staging and Production must use the ecommerce_app runtime login.");
    }

    private static void RequireDockerLogin(
        string? connectionString,
        string requiredUser,
        string transportMessage,
        string databaseMessage,
        string userMessage)
    {
        if (string.IsNullOrWhiteSpace(connectionString)
            || TrustedConnection.IsMatch(connectionString)
            || connectionString.Contains("SQLEXPRESS", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException(transportMessage);
        }

        var database = DatabaseName.Match(connectionString);
        if (!database.Success
            || !string.Equals(database.Groups[1].Value.Trim(), "ECommerceAI_Docker", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException(databaseMessage);
        }

        var user = SqlUser.Match(connectionString);
        if (!user.Success || !string.Equals(user.Groups[1].Value.Trim(), requiredUser, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException(userMessage);

        var password = SqlPassword.Match(connectionString);
        if (!password.Success || string.IsNullOrWhiteSpace(password.Groups[1].Value))
            throw new InvalidOperationException("The runtime SQL password is missing.");

        if (IsPlaceholder(password.Groups[1].Value))
            throw new InvalidOperationException("The runtime SQL password is still a placeholder.");
    }

    private static string RequireSecret(string? value, string name)
    {
        if (string.IsNullOrWhiteSpace(value) || value.Trim().Length < 32)
            throw new InvalidOperationException($"{name} is missing or too short.");

        var trimmed = value.Trim();
        var hash = Sha256(trimmed);
        if (hash == RetiredBrowserJwtSha256 || hash == RetiredInternalJwtSha256)
            throw new InvalidOperationException($"{name} is a retired Development secret.");

        if (IsPlaceholder(trimmed))
            throw new InvalidOperationException($"{name} is still a placeholder.");

        return trimmed;
    }

    private static void RejectRetiredPassword(string? value, string retiredHash, string name)
    {
        if (string.IsNullOrWhiteSpace(value))
            return;

        if (Sha256(value.Trim()) == retiredHash)
            throw new InvalidOperationException($"{name} is a retired Development secret.");
    }

    private static bool IsPlaceholder(string value)
    {
        var lowered = value.Trim().ToLowerInvariant();
        return PlaceholderMarkers.Any(marker => lowered.Contains(marker, StringComparison.Ordinal));
    }

    private static string Sha256(string value)
    {
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes(value));
        return Convert.ToHexString(bytes).ToLowerInvariant();
    }
}
