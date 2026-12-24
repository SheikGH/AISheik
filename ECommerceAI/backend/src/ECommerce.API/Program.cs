using System.Net;
using System.Text.Json.Serialization;
using ECommerce.API.Deployment;
using ECommerce.API.Middleware;
using ECommerce.API.RateLimiting;
using ECommerce.Application;
using ECommerce.Infrastructure;
using ECommerce.Infrastructure.Identity;
using ECommerce.Infrastructure.Persistence;
using Microsoft.AspNetCore.HttpOverrides;
using Microsoft.EntityFrameworkCore;
using Microsoft.OpenApi;

var builder = WebApplication.CreateBuilder(args);

if (DockerJobs.IsOneShot(args))
{
    try
    {
        await DockerJobs.RunAsync(args, builder.Configuration);
    }
    catch (Exception exception)
    {
        Console.Error.WriteLine(exception.Message);
        Environment.ExitCode = 1;
    }

    return;
}

DeploymentSecretGuard.ThrowIfUnsafe(builder.Configuration, builder.Environment.EnvironmentName);
var forwardedHeadersEnabled = builder.Configuration.GetValue("ForwardedHeaders:Enabled", false);
if (forwardedHeadersEnabled)
{
    var knownProxy = builder.Configuration["ForwardedHeaders:KnownProxy"];
    if (string.IsNullOrWhiteSpace(knownProxy) || !IPAddress.TryParse(knownProxy, out var proxyAddress))
    {
        throw new InvalidOperationException(
            "ForwardedHeaders:KnownProxy must be the Caddy container IP when forwarded headers are enabled.");
    }

    builder.Services.Configure<ForwardedHeadersOptions>(options =>
    {
        options.ForwardedHeaders = ForwardedHeaders.XForwardedFor | ForwardedHeaders.XForwardedProto;
        options.ForwardLimit = 1;
        options.KnownIPNetworks.Clear();
        options.KnownProxies.Clear();
        options.KnownProxies.Add(proxyAddress);
    });
}

builder.Services.AddApplication();
builder.Services.AddInfrastructure(builder.Configuration);
builder.Services.AddAiRateLimiting(builder.Configuration);

builder.Services.AddControllers()
    .AddJsonOptions(options =>
    {
        options.JsonSerializerOptions.Converters.Add(new JsonStringEnumConverter(namingPolicy: null, allowIntegerValues: false));
    });

builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen(options =>
{
    options.SwaggerDoc("v1", new OpenApiInfo
    {
        Title = "ECommerce.API",
        Version = "v1"
    });

    options.AddSecurityDefinition("Bearer", new OpenApiSecurityScheme
    {
        Name = "Authorization",
        Type = SecuritySchemeType.Http,
        Scheme = "bearer",
        BearerFormat = "JWT",
        In = ParameterLocation.Header,
        Description = "Enter JWT token only. Example: eyJhbGciOi..."
    });

    options.AddSecurityRequirement(document => new OpenApiSecurityRequirement
    {
        [new OpenApiSecuritySchemeReference("Bearer", document)] = []
    });
});

var app = builder.Build();

if (forwardedHeadersEnabled)
    app.UseForwardedHeaders();

if (app.Environment.IsDevelopment())
{
    await using var scope = app.Services.CreateAsyncScope();
    var db = scope.ServiceProvider.GetRequiredService<ECommerceDbContext>();
    await db.Database.MigrateAsync();
    await IdentityDataSeeder.SeedAsync(app.Services);
    await DemoCustomerDataSeeder.SeedAsync(app.Services);

    app.UseSwagger();
    app.UseSwaggerUI();
}

app.UseMiddleware<ExceptionHandlingMiddleware>();

if (!string.Equals(app.Configuration["DisableHttpsRedirection"], "true", StringComparison.OrdinalIgnoreCase))
{
    app.UseHttpsRedirection();
}

app.UseAuthentication();
app.UseAuthorization();
// After auth so AI policies can partition by verified JWT subject (not client-supplied ids).
app.UseRateLimiter();
app.MapControllers();

app.Run();

public partial class Program;
