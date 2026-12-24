using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.DTOs;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

public class CategoriesApiTests : ApiTestBase
{
    public CategoriesApiTests(CustomWebApplicationFactory factory) : base(factory)
    {
    }

    [Fact]
    public async Task Get_categories_returns_seed_data()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Get, "/api/categories"));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var categories = await ReadAsync<List<CategoryDto>>(response);
        categories.Should().HaveCount(3);
        categories.Select(category => category.Name).Should().Contain(["Electronics", "Clothing", "Books"]);
    }

    [Fact]
    public async Task Get_category_by_id_returns_item_or_not_found()
    {
        var found = await Client.SendAsync(Request(HttpMethod.Get, "/api/categories/1"));
        found.StatusCode.Should().Be(HttpStatusCode.OK);

        var missing = await Client.SendAsync(Request(HttpMethod.Get, "/api/categories/999"));
        missing.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task Create_update_and_soft_delete_category()
    {
        var admin = await LoginAdminAsync();
        var user = await RegisterAsync();

        var forbiddenForUser = await Client.SendAsync(Request(HttpMethod.Post, "/api/categories", new
        {
            name = "Home",
            description = "Home goods"
        }, user.Token));
        forbiddenForUser.StatusCode.Should().Be(HttpStatusCode.Forbidden);

        var duplicate = await Client.SendAsync(Request(HttpMethod.Post, "/api/categories", new
        {
            name = "Electronics",
            description = "dup"
        }, admin.Token));
        duplicate.StatusCode.Should().Be(HttpStatusCode.Conflict);

        var createdResponse = await Client.SendAsync(Request(HttpMethod.Post, "/api/categories", new
        {
            name = "Home",
            description = "Home goods"
        }, admin.Token));
        createdResponse.StatusCode.Should().Be(HttpStatusCode.Created);
        var created = await ReadAsync<CategoryDto>(createdResponse);

        var updatedResponse = await Client.SendAsync(Request(HttpMethod.Put, $"/api/categories/{created.Id}", new
        {
            name = "Home Office",
            description = "Updated",
            isActive = true
        }, admin.Token));
        updatedResponse.StatusCode.Should().Be(HttpStatusCode.OK);
        var updated = await ReadAsync<CategoryDto>(updatedResponse);
        updated.Name.Should().Be("Home Office");

        var blocked = await Client.SendAsync(Request(HttpMethod.Delete, "/api/categories/1", bearerToken: admin.Token));
        blocked.StatusCode.Should().Be(HttpStatusCode.Conflict);

        var deleted = await Client.SendAsync(Request(HttpMethod.Delete, $"/api/categories/{created.Id}", bearerToken: admin.Token));
        deleted.StatusCode.Should().Be(HttpStatusCode.NoContent);

        var afterDelete = await Client.SendAsync(Request(HttpMethod.Get, $"/api/categories/{created.Id}"));
        var inactive = await ReadAsync<CategoryDto>(afterDelete);
        inactive.IsActive.Should().BeFalse();
    }
}
