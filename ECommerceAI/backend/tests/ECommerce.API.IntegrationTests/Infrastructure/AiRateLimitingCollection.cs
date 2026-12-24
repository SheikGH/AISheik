namespace ECommerce.API.IntegrationTests.Infrastructure;

[CollectionDefinition(Name)]
public sealed class AiRateLimitingCollection : ICollectionFixture<AiRateLimitingWebApplicationFactory>
{
    public const string Name = "AiRateLimiting";
}
