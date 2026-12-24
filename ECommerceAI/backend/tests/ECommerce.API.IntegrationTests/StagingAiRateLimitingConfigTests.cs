using System.Text.Json;
using ECommerce.API.RateLimiting;
using FluentAssertions;
using Microsoft.Extensions.Configuration;

namespace ECommerce.API.IntegrationTests;

/// <summary>
/// Phase 10 Unit 5D — Staging tightens chat rate only; Development stays at the base default.
/// </summary>
public class StagingAiRateLimitingConfigTests
{
    [Fact]
    public void Staging_chat_permit_limit_is_six_per_window()
    {
        var apiDir = FindApiProjectDirectory();
        var config = new ConfigurationBuilder()
            .SetBasePath(apiDir)
            .AddJsonFile("appsettings.json", optional: false)
            .AddJsonFile("appsettings.Staging.json", optional: false)
            .Build();

        var options = new AiRateLimitingOptions();
        config.GetSection(AiRateLimitingOptions.SectionName).Bind(options);

        options.ChatPermitLimit.Should().Be(6);
        options.WindowSeconds.Should().Be(60);
    }

    [Fact]
    public void Development_chat_permit_limit_stays_at_ten()
    {
        var apiDir = FindApiProjectDirectory();
        var config = new ConfigurationBuilder()
            .SetBasePath(apiDir)
            .AddJsonFile("appsettings.json", optional: false)
            .AddJsonFile("appsettings.Development.json", optional: false)
            .Build();

        var options = new AiRateLimitingOptions();
        config.GetSection(AiRateLimitingOptions.SectionName).Bind(options);

        options.ChatPermitLimit.Should().Be(10);
    }

    [Fact]
    public void Staging_json_only_overrides_chat_permit_limit()
    {
        var path = Path.Combine(FindApiProjectDirectory(), "appsettings.Staging.json");
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        var rate = document.RootElement.GetProperty("AiRateLimiting");
        rate.GetProperty("ChatPermitLimit").GetInt32().Should().Be(6);
        rate.TryGetProperty("HealthPermitLimit", out _).Should().BeFalse();
    }

    private static string FindApiProjectDirectory()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null
               && !File.Exists(Path.Combine(directory.FullName, "backend", "src", "ECommerce.API", "appsettings.Staging.json")))
        {
            directory = directory.Parent;
        }

        directory.Should().NotBeNull();
        return Path.Combine(directory!.FullName, "backend", "src", "ECommerce.API");
    }
}
