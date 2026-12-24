using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using ECommerce.Application.DTOs;
using ECommerce.Infrastructure.Identity;
using ECommerce.Infrastructure.Persistence;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace ECommerce.API.IntegrationTests.Infrastructure;

[Collection(ApiCollection.Name)]
public abstract class ApiTestBase : IAsyncLifetime
{
    protected static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        Converters = { new JsonStringEnumConverter() }
    };

    protected ApiTestBase(CustomWebApplicationFactory factory)
    {
        Factory = factory;
        Client = factory.CreateClient();
    }

    protected CustomWebApplicationFactory Factory { get; }

    protected HttpClient Client { get; }

    public async Task InitializeAsync()
    {
        await using var scope = Factory.Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<ECommerceDbContext>();
        await db.Database.EnsureDeletedAsync();
        await db.Database.MigrateAsync();
        await IdentityDataSeeder.SeedAsync(Factory.Services);
    }

    public Task DisposeAsync() => Task.CompletedTask;

    public static StringContent JsonBody(object payload) =>
        new(JsonSerializer.Serialize(payload, JsonOptions), Encoding.UTF8, "application/json");

    public static async Task<T> ReadAsync<T>(HttpResponseMessage response)
    {
        var payload = await response.Content.ReadFromJsonAsync<T>(JsonOptions);
        return payload ?? throw new InvalidOperationException("Response body was empty.");
    }

    public static HttpRequestMessage Request(
        HttpMethod method,
        string url,
        object? body = null,
        string? bearerToken = null)
    {
        var request = new HttpRequestMessage(method, url);
        request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));

        if (!string.IsNullOrWhiteSpace(bearerToken))
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearerToken);

        if (body is not null)
            request.Content = JsonBody(body);

        return request;
    }

    protected async Task<AuthResponseDto> RegisterAsync(
        string? email = null,
        string password = "Password1",
        string fullName = "Test User")
    {
        email ??= $"user_{Guid.NewGuid():N}@example.com";

        var response = await Client.SendAsync(Request(HttpMethod.Post, "/api/auth/register", new
        {
            email,
            password,
            fullName
        }));

        response.EnsureSuccessStatusCode();
        return await ReadAsync<AuthResponseDto>(response);
    }

    protected async Task<AuthResponseDto> LoginAdminAsync()
    {
        var response = await Client.SendAsync(Request(HttpMethod.Post, "/api/auth/login", new
        {
            email = "admin@ecommerce.ai",
            password = "Admin123!"
        }));

        response.EnsureSuccessStatusCode();
        return await ReadAsync<AuthResponseDto>(response);
    }
}
