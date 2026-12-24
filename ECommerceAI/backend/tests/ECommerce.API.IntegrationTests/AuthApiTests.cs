using System.Net;
using ECommerce.API.IntegrationTests.Infrastructure;
using ECommerce.Application.DTOs;
using FluentAssertions;

namespace ECommerce.API.IntegrationTests;

public class AuthApiTests : ApiTestBase
{
    public AuthApiTests(CustomWebApplicationFactory factory) : base(factory)
    {
    }

    [Fact]
    public async Task Register_and_login_return_jwt()
    {
        var email = $"auth_{Guid.NewGuid():N}@example.com";

        var registerResponse = await Client.SendAsync(Request(HttpMethod.Post, "/api/auth/register", new
        {
            email,
            password = "Password1",
            fullName = "Auth User"
        }));
        registerResponse.StatusCode.Should().Be(HttpStatusCode.Created);
        var registered = await ReadAsync<AuthResponseDto>(registerResponse);
        registered.Token.Should().NotBeNullOrWhiteSpace();
        registered.Email.Should().Be(email);
        registered.Roles.Should().ContainSingle("User");

        var duplicate = await Client.SendAsync(Request(HttpMethod.Post, "/api/auth/register", new
        {
            email,
            password = "Password1",
            fullName = "Auth User"
        }));
        duplicate.StatusCode.Should().Be(HttpStatusCode.Conflict);

        var loginResponse = await Client.SendAsync(Request(HttpMethod.Post, "/api/auth/login", new
        {
            email,
            password = "Password1"
        }));
        loginResponse.StatusCode.Should().Be(HttpStatusCode.OK);
        var login = await ReadAsync<AuthResponseDto>(loginResponse);
        login.Token.Should().NotBeNullOrWhiteSpace();
        login.UserId.Should().Be(registered.UserId);
        login.Roles.Should().ContainSingle("User");

        var adminLogin = await Client.SendAsync(Request(HttpMethod.Post, "/api/auth/login", new
        {
            email = "admin@ecommerce.ai",
            password = "Admin123!"
        }));
        adminLogin.StatusCode.Should().Be(HttpStatusCode.OK);
        var admin = await ReadAsync<AuthResponseDto>(adminLogin);
        admin.Roles.Should().Contain("Admin");

        var badLogin = await Client.SendAsync(Request(HttpMethod.Post, "/api/auth/login", new
        {
            email,
            password = "WrongPassword1"
        }));
        badLogin.StatusCode.Should().Be(HttpStatusCode.Unauthorized);
    }

    [Fact]
    public async Task Register_validates_input()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Post, "/api/auth/register", new
        {
            email = "not-an-email",
            password = "short",
            fullName = ""
        }));

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
    }
}
