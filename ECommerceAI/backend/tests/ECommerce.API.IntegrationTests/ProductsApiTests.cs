using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

public class ProductsApiTests : ApiTestBase
{
    public ProductsApiTests(CustomWebApplicationFactory factory) : base(factory)
    {
    }

    [Fact]
    public async Task Get_products_returns_paged_seed_data()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Get, "/api/products?page=1&pageSize=2"));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var page = await ReadAsync<PagedResult<ProductDto>>(response);
        page.Items.Should().HaveCount(2);
        page.TotalCount.Should().Be(5);
        page.TotalPages.Should().Be(3);
    }

    [Fact]
    public async Task Get_product_by_id_returns_item_or_not_found()
    {
        var found = await Client.SendAsync(Request(HttpMethod.Get, "/api/products/1"));
        found.StatusCode.Should().Be(HttpStatusCode.OK);
        var product = await ReadAsync<ProductDto>(found);
        product.Name.Should().Be("Laptop");

        var missing = await Client.SendAsync(Request(HttpMethod.Get, "/api/products/999"));
        missing.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task Search_products_validates_and_filters()
    {
        var invalid = await Client.SendAsync(Request(HttpMethod.Get, "/api/products/search"));
        invalid.StatusCode.Should().Be(HttpStatusCode.BadRequest);

        var valid = await Client.SendAsync(Request(HttpMethod.Get, "/api/products/search?search=laptop&categoryId=1"));
        valid.StatusCode.Should().Be(HttpStatusCode.OK);
        var page = await ReadAsync<PagedResult<ProductDto>>(valid);
        page.TotalCount.Should().Be(1);
        page.Items[0].Name.Should().Be("Laptop");
    }

    [Fact]
    public async Task Create_update_and_soft_delete_product()
    {
        var admin = await LoginAdminAsync();
        var user = await RegisterAsync();

        var forbiddenForUser = await Client.SendAsync(Request(HttpMethod.Post, "/api/products", new
        {
            name = "Camera",
            price = 100,
            stockQuantity = 5,
            categoryId = 1
        }, user.Token));
        forbiddenForUser.StatusCode.Should().Be(HttpStatusCode.Forbidden);

        var invalid = await Client.SendAsync(Request(HttpMethod.Post, "/api/products", new
        {
            name = "",
            price = 0,
            stockQuantity = -1,
            categoryId = 0
        }, admin.Token));
        invalid.StatusCode.Should().Be(HttpStatusCode.BadRequest);

        var unknownCategory = await Client.SendAsync(Request(HttpMethod.Post, "/api/products", new
        {
            name = "Camera",
            price = 100,
            stockQuantity = 5,
            categoryId = 99
        }, admin.Token));
        unknownCategory.StatusCode.Should().Be(HttpStatusCode.NotFound);

        var createdResponse = await Client.SendAsync(Request(HttpMethod.Post, "/api/products", new
        {
            name = "Keyboard",
            description = "Mechanical keyboard",
            price = 79.5m,
            stockQuantity = 15,
            categoryId = 1,
            imageUrl = "https://example.com/keyboard.png"
        }, admin.Token));
        createdResponse.StatusCode.Should().Be(HttpStatusCode.Created);
        var created = await ReadAsync<ProductDto>(createdResponse);
        created.Id.Should().BeGreaterThan(0);
        created.Name.Should().Be("Keyboard");

        var updatedResponse = await Client.SendAsync(Request(HttpMethod.Put, $"/api/products/{created.Id}", new
        {
            name = "Keyboard Pro",
            description = "Updated",
            price = 89m,
            stockQuantity = 12,
            categoryId = 1,
            imageUrl = "https://example.com/keyboard.png",
            isActive = true
        }, admin.Token));
        updatedResponse.StatusCode.Should().Be(HttpStatusCode.OK);
        var updated = await ReadAsync<ProductDto>(updatedResponse);
        updated.Name.Should().Be("Keyboard Pro");

        var deleted = await Client.SendAsync(Request(HttpMethod.Delete, $"/api/products/{created.Id}", bearerToken: admin.Token));
        deleted.StatusCode.Should().Be(HttpStatusCode.NoContent);

        var afterDelete = await Client.SendAsync(Request(HttpMethod.Get, $"/api/products/{created.Id}"));
        afterDelete.StatusCode.Should().Be(HttpStatusCode.OK);
        var inactive = await ReadAsync<ProductDto>(afterDelete);
        inactive.IsActive.Should().BeFalse();
    }

    [Fact]
    public async Task Filter_by_category_returns_matching_products()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Get, "/api/products?categoryId=2&isActive=true"));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var page = await ReadAsync<PagedResult<ProductDto>>(response);
        page.TotalCount.Should().Be(1);
        page.Items[0].Name.Should().Be("T-Shirt");
    }
}
