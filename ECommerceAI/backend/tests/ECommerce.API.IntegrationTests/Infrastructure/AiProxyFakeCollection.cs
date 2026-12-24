namespace ECommerce.API.IntegrationTests.Infrastructure;

[CollectionDefinition(Name)]
public sealed class AiProxyFakeCollection : ICollectionFixture<AiProxyWebApplicationFactory>
{
    public const string Name = "AiProxyFake";
}
