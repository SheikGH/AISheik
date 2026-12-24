using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.DTOs;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

public class CartApiTests : ApiTestBase
{
    public CartApiTests(CustomWebApplicationFactory factory) : base(factory)
    {
    }

    [Fact]
    public async Task Cart_requires_jwt()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Get, "/api/cart"));

        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task Add_update_remove_and_clear_cart()
    {
        var auth = await RegisterAsync();

        var empty = await Client.SendAsync(Request(HttpMethod.Get, "/api/cart", bearerToken: auth.Token));
        empty.StatusCode.Should().Be(HttpStatusCode.OK);
        var cart = await ReadAsync<CartDto>(empty);
        cart.Items.Should().BeEmpty();
        cart.CustomerId.Should().Be(auth.UserId);

        var added = await Client.SendAsync(Request(HttpMethod.Post, "/api/cart/items", new
        {
            productId = 1,
            quantity = 2
        }, auth.Token));
        added.StatusCode.Should().Be(HttpStatusCode.OK);
        cart = await ReadAsync<CartDto>(added);
        cart.Items.Should().ContainSingle();
        cart.Items[0].Quantity.Should().Be(2);
        cart.Total.Should().Be(5000m);

        var increased = await Client.SendAsync(Request(HttpMethod.Post, "/api/cart/items", new
        {
            productId = 1,
            quantity = 1
        }, auth.Token));
        cart = await ReadAsync<CartDto>(increased);
        cart.Items[0].Quantity.Should().Be(3);

        var overStock = await Client.SendAsync(Request(HttpMethod.Put, "/api/cart/items/1", new
        {
            quantity = 1000
        }, auth.Token));
        overStock.StatusCode.Should().Be(HttpStatusCode.Conflict);

        var updated = await Client.SendAsync(Request(HttpMethod.Put, "/api/cart/items/1", new
        {
            quantity = 2
        }, auth.Token));
        updated.StatusCode.Should().Be(HttpStatusCode.OK);

        var missing = await Client.SendAsync(Request(HttpMethod.Delete, "/api/cart/items/99", bearerToken: auth.Token));
        missing.StatusCode.Should().Be(HttpStatusCode.NotFound);

        var removed = await Client.SendAsync(Request(HttpMethod.Delete, "/api/cart/items/1", bearerToken: auth.Token));
        removed.StatusCode.Should().Be(HttpStatusCode.NoContent);

        await Client.SendAsync(Request(HttpMethod.Post, "/api/cart/items", new
        {
            productId = 4,
            quantity = 1
        }, auth.Token));

        var cleared = await Client.SendAsync(Request(HttpMethod.Delete, "/api/cart", bearerToken: auth.Token));
        cleared.StatusCode.Should().Be(HttpStatusCode.NoContent);

        var afterClear = await Client.SendAsync(Request(HttpMethod.Get, "/api/cart", bearerToken: auth.Token));
        cart = await ReadAsync<CartDto>(afterClear);
        cart.Items.Should().BeEmpty();
    }
}
