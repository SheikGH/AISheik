using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Enums;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

public class OrdersApiTests : ApiTestBase
{
    public OrdersApiTests(CustomWebApplicationFactory factory) : base(factory)
    {
    }

    [Fact]
    public async Task Create_order_from_cart_updates_stock_and_clears_cart()
    {
        var auth = await RegisterAsync();
        var other = await RegisterAsync();
        var admin = await LoginAdminAsync();

        var unauthorized = await Client.SendAsync(Request(HttpMethod.Post, "/api/orders"));
        unauthorized.StatusCode.Should().Be(HttpStatusCode.Unauthorized);

        var adminForbidden = await Client.SendAsync(Request(HttpMethod.Post, "/api/orders", bearerToken: admin.Token));
        adminForbidden.StatusCode.Should().Be(HttpStatusCode.Forbidden);

        var emptyOrder = await Client.SendAsync(Request(HttpMethod.Post, "/api/orders", bearerToken: other.Token));
        emptyOrder.StatusCode.Should().Be(HttpStatusCode.Conflict);

        await Client.SendAsync(Request(HttpMethod.Post, "/api/cart/items", new
        {
            productId = 1,
            quantity = 2
        }, auth.Token));

        var createdResponse = await Client.SendAsync(Request(HttpMethod.Post, "/api/orders", bearerToken: auth.Token));
        createdResponse.StatusCode.Should().Be(HttpStatusCode.Created);
        var order = await ReadAsync<OrderDto>(createdResponse);
        order.Status.Should().Be(OrderStatus.Pending);
        order.Total.Should().Be(5000m);
        order.CustomerId.Should().Be(auth.UserId);
        order.Items.Should().ContainSingle();
        order.Items[0].ProductName.Should().Be("Laptop");

        var cartResponse = await Client.SendAsync(Request(HttpMethod.Get, "/api/cart", bearerToken: auth.Token));
        var cart = await ReadAsync<CartDto>(cartResponse);
        cart.Items.Should().BeEmpty();

        var productResponse = await Client.SendAsync(Request(HttpMethod.Get, "/api/products/1"));
        var product = await ReadAsync<ProductDto>(productResponse);
        product.StockQuantity.Should().Be(8);
    }

    [Fact]
    public async Task Get_orders_and_update_status_with_cancel_restoring_stock()
    {
        var auth = await RegisterAsync();
        var other = await RegisterAsync();
        var admin = await LoginAdminAsync();

        await Client.SendAsync(Request(HttpMethod.Post, "/api/cart/items", new
        {
            productId = 1,
            quantity = 2
        }, auth.Token));

        var createdResponse = await Client.SendAsync(Request(HttpMethod.Post, "/api/orders", bearerToken: auth.Token));
        var order = await ReadAsync<OrderDto>(createdResponse);

        var byId = await Client.SendAsync(Request(HttpMethod.Get, $"/api/orders/{order.Id}", bearerToken: auth.Token));
        byId.StatusCode.Should().Be(HttpStatusCode.OK);

        var otherUserBlocked = await Client.SendAsync(Request(HttpMethod.Get, $"/api/orders/{order.Id}", bearerToken: other.Token));
        otherUserBlocked.StatusCode.Should().Be(HttpStatusCode.NotFound);

        var adminCanView = await Client.SendAsync(Request(HttpMethod.Get, $"/api/orders/{order.Id}", bearerToken: admin.Token));
        adminCanView.StatusCode.Should().Be(HttpStatusCode.OK);

        var missing = await Client.SendAsync(Request(HttpMethod.Get, "/api/orders/999999", bearerToken: auth.Token));
        missing.StatusCode.Should().Be(HttpStatusCode.NotFound);

        var customerOrders = await Client.SendAsync(Request(HttpMethod.Get, "/api/orders/customer", bearerToken: auth.Token));
        customerOrders.StatusCode.Should().Be(HttpStatusCode.OK);
        var mine = await ReadAsync<PagedResult<OrderDto>>(customerOrders);
        mine.TotalCount.Should().Be(1);

        var userCannotListAll = await Client.SendAsync(Request(HttpMethod.Get, "/api/orders?status=Pending", bearerToken: auth.Token));
        userCannotListAll.StatusCode.Should().Be(HttpStatusCode.Forbidden);

        var adminList = await Client.SendAsync(Request(HttpMethod.Get, "/api/orders?status=Pending", bearerToken: admin.Token));
        adminList.StatusCode.Should().Be(HttpStatusCode.OK);

        var userCannotUpdate = await Client.SendAsync(Request(HttpMethod.Put, $"/api/orders/{order.Id}/status", new
        {
            status = "Processing"
        }, auth.Token));
        userCannotUpdate.StatusCode.Should().Be(HttpStatusCode.Forbidden);

        var badJump = await Client.SendAsync(Request(HttpMethod.Put, $"/api/orders/{order.Id}/status", new
        {
            status = "Delivered"
        }, admin.Token));
        badJump.StatusCode.Should().Be(HttpStatusCode.Conflict);

        var processing = await Client.SendAsync(Request(HttpMethod.Put, $"/api/orders/{order.Id}/status", new
        {
            status = "Processing"
        }, admin.Token));
        processing.StatusCode.Should().Be(HttpStatusCode.OK);

        var cancelled = await Client.SendAsync(Request(HttpMethod.Put, $"/api/orders/{order.Id}/status", new
        {
            status = "Cancelled"
        }, admin.Token));
        cancelled.StatusCode.Should().Be(HttpStatusCode.OK);
        var cancelledOrder = await ReadAsync<OrderDto>(cancelled);
        cancelledOrder.Status.Should().Be(OrderStatus.Cancelled);

        var productResponse = await Client.SendAsync(Request(HttpMethod.Get, "/api/products/1"));
        var product = await ReadAsync<ProductDto>(productResponse);
        product.StockQuantity.Should().Be(10);

        var shipCancelled = await Client.SendAsync(Request(HttpMethod.Put, $"/api/orders/{order.Id}/status", new
        {
            status = "Shipped"
        }, admin.Token));
        shipCancelled.StatusCode.Should().Be(HttpStatusCode.Conflict);
    }
}
