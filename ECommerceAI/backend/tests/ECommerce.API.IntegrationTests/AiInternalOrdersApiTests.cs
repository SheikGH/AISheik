using System.IdentityModel.Tokens.Jwt;
using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Constants;
using ECommerce.Domain.Enums;
using FluentAssertions;
using Microsoft.Extensions.DependencyInjection;

namespace ECommerce.API.IntegrationTests;

public class AiInternalOrdersApiTests : ApiTestBase
{
    public AiInternalOrdersApiTests(CustomWebApplicationFactory factory) : base(factory)
    {
    }

    [Fact]
    public async Task List_without_token_returns_401()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Get, "/api/ai-internal/orders"));
        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task List_with_browser_jwt_returns_401()
    {
        var user = await RegisterAsync();
        var response = await Client.SendAsync(Request(
            HttpMethod.Get,
            "/api/ai-internal/orders",
            bearerToken: user.Token));

        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task List_with_service_internal_jwt_returns_403()
    {
        var token = MintInternalToken(new AiCallerContext(
            UserId: null,
            Email: null,
            Roles: [],
            CorrelationId: Guid.NewGuid().ToString("N"),
            IsServiceCall: true));

        var response = await Client.SendAsync(Request(
            HttpMethod.Get,
            "/api/ai-internal/orders",
            bearerToken: token));

        response.StatusCode.Should().Be(HttpStatusCode.Forbidden);
    }

    [Fact]
    public async Task List_with_admin_only_internal_jwt_returns_403()
    {
        var admin = await LoginAdminAsync();
        var token = MintInternalToken(new AiCallerContext(
            UserId: admin.UserId,
            Email: "admin@ecommerce.ai",
            Roles: [AppRoles.Admin],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Get,
            "/api/ai-internal/orders",
            bearerToken: token));

        response.StatusCode.Should().Be(HttpStatusCode.Forbidden);
    }

    [Fact]
    public async Task List_returns_only_caller_orders()
    {
        var userA = await RegisterAsync();
        var userB = await RegisterAsync();
        var orderA = await PlaceOrderAsync(userA.Token, productId: 1, quantity: 1);
        await PlaceOrderAsync(userB.Token, productId: 2, quantity: 1);

        var tokenA = MintInternalToken(new AiCallerContext(
            UserId: userA.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Get,
            "/api/ai-internal/orders",
            bearerToken: tokenA));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var page = await ReadAsync<PagedResult<OrderDto>>(response);
        page.TotalCount.Should().Be(1);
        page.Items.Should().ContainSingle(order => order.Id == orderA.Id && order.CustomerId == userA.UserId);
    }

    [Fact]
    public async Task GetById_for_other_users_order_returns_404()
    {
        var userA = await RegisterAsync();
        var userB = await RegisterAsync();
        var orderA = await PlaceOrderAsync(userA.Token, productId: 1, quantity: 1);

        var tokenB = MintInternalToken(new AiCallerContext(
            UserId: userB.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Get,
            $"/api/ai-internal/orders/{orderA.Id}",
            bearerToken: tokenB));

        response.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task GetById_for_own_order_returns_200()
    {
        var user = await RegisterAsync();
        var order = await PlaceOrderAsync(user.Token, productId: 1, quantity: 1);

        var token = MintInternalToken(new AiCallerContext(
            UserId: user.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Get,
            $"/api/ai-internal/orders/{order.Id}",
            bearerToken: token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var dto = await ReadAsync<OrderDto>(response);
        dto.Id.Should().Be(order.Id);
        dto.CustomerId.Should().Be(user.UserId);
    }

    [Fact]
    public async Task List_with_no_orders_returns_empty_page()
    {
        var user = await RegisterAsync();
        var token = MintInternalToken(new AiCallerContext(
            UserId: user.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Get,
            "/api/ai-internal/orders",
            bearerToken: token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var page = await ReadAsync<PagedResult<OrderDto>>(response);
        page.TotalCount.Should().Be(0);
        page.Items.Should().BeEmpty();
    }

    [Fact]
    public async Task Internal_ai_token_does_not_include_email_claim()
    {
        var user = await RegisterAsync();
        var token = MintInternalToken(new AiCallerContext(
            UserId: user.UserId,
            Email: "should-not-appear@example.com",
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var jwt = new JwtSecurityTokenHandler().ReadJwtToken(token);
        jwt.Claims.Select(claim => claim.Type)
            .Should()
            .NotContain(JwtRegisteredClaimNames.Email)
            .And.NotContain("email");
        jwt.Payload.SerializeToJson().Should().NotContain("should-not-appear@example.com");
    }

    [Fact]
    public async Task Cancel_own_pending_order_returns_200()
    {
        var user = await RegisterAsync();
        var order = await PlaceOrderAsync(user.Token, productId: 1, quantity: 1);
        var token = MintInternalToken(new AiCallerContext(
            UserId: user.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            $"/api/ai-internal/orders/{order.Id}/cancel",
            bearerToken: token));

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var dto = await ReadAsync<OrderDto>(response);
        dto.Id.Should().Be(order.Id);
        dto.Status.Should().Be(OrderStatus.Cancelled);
    }

    [Fact]
    public async Task Cancel_other_users_order_returns_404()
    {
        var userA = await RegisterAsync();
        var userB = await RegisterAsync();
        var orderA = await PlaceOrderAsync(userA.Token, productId: 1, quantity: 1);
        var tokenB = MintInternalToken(new AiCallerContext(
            UserId: userB.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            $"/api/ai-internal/orders/{orderA.Id}/cancel",
            bearerToken: tokenB));

        response.StatusCode.Should().Be(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task Cancel_shipped_order_returns_409()
    {
        var user = await RegisterAsync();
        var order = await PlaceOrderAsync(user.Token, productId: 1, quantity: 1);
        var admin = await LoginAdminAsync();

        // Advance Pending -> Processing -> Shipped via admin status API
        (await Client.SendAsync(Request(
            HttpMethod.Put,
            $"/api/orders/{order.Id}/status",
            new { status = "Processing" },
            admin.Token))).EnsureSuccessStatusCode();
        (await Client.SendAsync(Request(
            HttpMethod.Put,
            $"/api/orders/{order.Id}/status",
            new { status = "Shipped" },
            admin.Token))).EnsureSuccessStatusCode();

        var token = MintInternalToken(new AiCallerContext(
            UserId: user.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            $"/api/ai-internal/orders/{order.Id}/cancel",
            bearerToken: token));

        response.StatusCode.Should().Be(HttpStatusCode.Conflict);
    }

    [Fact]
    public async Task Cancel_without_token_returns_401()
    {
        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/ai-internal/orders/1/cancel"));
        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task Place_from_cart_returns_201()
    {
        var user = await RegisterAsync();
        var add = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/cart/items",
            new { productId = 1, quantity = 1 },
            user.Token));
        add.EnsureSuccessStatusCode();

        var token = MintInternalToken(new AiCallerContext(
            UserId: user.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/ai-internal/orders",
            bearerToken: token));

        response.StatusCode.Should().Be(HttpStatusCode.Created);
        var dto = await ReadAsync<OrderDto>(response);
        dto.CustomerId.Should().Be(user.UserId);
        dto.Status.Should().Be(OrderStatus.Pending);
        dto.Id.Should().BeGreaterThan(0);
    }

    [Fact]
    public async Task Place_with_empty_cart_returns_409()
    {
        var user = await RegisterAsync();
        var token = MintInternalToken(new AiCallerContext(
            UserId: user.UserId,
            Email: null,
            Roles: [AppRoles.User],
            CorrelationId: Guid.NewGuid().ToString("N")));

        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/ai-internal/orders",
            bearerToken: token));

        response.StatusCode.Should().Be(HttpStatusCode.Conflict);
    }

    [Fact]
    public async Task Place_without_token_returns_401()
    {
        var response = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/ai-internal/orders"));
        response.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    private string MintInternalToken(AiCallerContext caller)
    {
        using var scope = Factory.Services.CreateScope();
        var tokens = scope.ServiceProvider.GetRequiredService<IInternalAiTokenService>();
        return tokens.CreateToken(caller);
    }

    private async Task<OrderDto> PlaceOrderAsync(string browserToken, int productId, int quantity)
    {
        var add = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/cart/items",
            new { productId, quantity },
            browserToken));
        add.EnsureSuccessStatusCode();

        var created = await Client.SendAsync(Request(
            HttpMethod.Post,
            "/api/orders",
            bearerToken: browserToken));
        created.EnsureSuccessStatusCode();
        return await ReadAsync<OrderDto>(created);
    }
}
