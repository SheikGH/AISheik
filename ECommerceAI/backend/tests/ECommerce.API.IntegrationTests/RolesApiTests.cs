using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

public class RolesApiTests : ApiTestBase
{
    public RolesApiTests(CustomWebApplicationFactory factory) : base(factory)
    {
    }

    [Fact]
    public async Task User_cannot_access_admin_endpoints_and_admin_cannot_access_user_cart()
    {
        var user = await RegisterAsync();
        var admin = await LoginAdminAsync();

        var userAdminBlocked = await Client.SendAsync(Request(HttpMethod.Get, "/api/orders", bearerToken: user.Token));
        userAdminBlocked.StatusCode.Should().Be(HttpStatusCode.Forbidden);

        var adminCartBlocked = await Client.SendAsync(Request(HttpMethod.Get, "/api/cart", bearerToken: admin.Token));
        adminCartBlocked.StatusCode.Should().Be(HttpStatusCode.Forbidden);

        var adminCustomerOrdersBlocked = await Client.SendAsync(
            Request(HttpMethod.Get, "/api/orders/customer", bearerToken: admin.Token));
        adminCustomerOrdersBlocked.StatusCode.Should().Be(HttpStatusCode.Forbidden);
    }
}
