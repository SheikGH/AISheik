namespace ECommerce.API.IntegrationTests.Infrastructure;

[CollectionDefinition(Name)]
public sealed class ApiCollection : ICollectionFixture<CustomWebApplicationFactory>
{
    public const string Name = "ApiIntegration";
}
