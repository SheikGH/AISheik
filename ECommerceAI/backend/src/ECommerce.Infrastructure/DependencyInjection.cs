using System.Security.Claims;
using System.Text;
using ECommerce.Application.Abstractions;
using ECommerce.Application.Abstractions.Ai;
using ECommerce.Domain.Constants;
using ECommerce.Infrastructure.Ai;
using ECommerce.Infrastructure.Identity;
using ECommerce.Infrastructure.Persistence;
using Microsoft.AspNetCore.Authentication.JwtBearer;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Identity;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.IdentityModel.Tokens;

namespace ECommerce.Infrastructure;

public static class DependencyInjection
{
    public static IServiceCollection AddInfrastructure(this IServiceCollection services, IConfiguration configuration)
    {
        var connectionString = configuration.GetConnectionString("DefaultConnection");

        if (string.IsNullOrWhiteSpace(connectionString))
            throw new InvalidOperationException("Connection string 'DefaultConnection' was not found.");

        services.Configure<JwtSettings>(configuration.GetSection(JwtSettings.SectionName));
        var jwtSettings = configuration.GetSection(JwtSettings.SectionName).Get<JwtSettings>()
            ?? throw new InvalidOperationException("JWT settings were not found.");

        if (string.IsNullOrWhiteSpace(jwtSettings.Key) || jwtSettings.Key.Length < 32)
            throw new InvalidOperationException("JWT key must be configured and at least 32 characters.");

        services.Configure<AiServiceOptions>(configuration.GetSection(AiServiceOptions.SectionName));
        services.Configure<InternalAiJwtSettings>(configuration.GetSection(InternalAiJwtSettings.SectionName));
        var internalAiJwt = configuration.GetSection(InternalAiJwtSettings.SectionName).Get<InternalAiJwtSettings>()
            ?? throw new InvalidOperationException("Internal AI JWT settings were not found.");

        if (string.IsNullOrWhiteSpace(internalAiJwt.Key) || internalAiJwt.Key.Length < 32)
            throw new InvalidOperationException("InternalAiJwt:Key must be configured and at least 32 characters.");

        services.AddDbContext<ECommerceDbContext>(options =>
            options.UseSqlServer(connectionString, sql =>
                sql.MigrationsAssembly(typeof(ECommerceDbContext).Assembly.GetName().Name)));

        services
            .AddIdentity<ApplicationUser, IdentityRole<Guid>>(options =>
            {
                options.Password.RequiredLength = 8;
                options.Password.RequireDigit = true;
                options.Password.RequireLowercase = true;
                options.Password.RequireUppercase = true;
                options.Password.RequireNonAlphanumeric = false;
                options.User.RequireUniqueEmail = true;
            })
            .AddEntityFrameworkStores<ECommerceDbContext>()
            .AddDefaultTokenProviders();

        services
            .AddAuthentication(options =>
            {
                options.DefaultAuthenticateScheme = JwtBearerDefaults.AuthenticationScheme;
                options.DefaultChallengeScheme = JwtBearerDefaults.AuthenticationScheme;
            })
            .AddJwtBearer(options =>
            {
                options.MapInboundClaims = false;
                options.TokenValidationParameters = new TokenValidationParameters
                {
                    ValidateIssuer = true,
                    ValidateAudience = true,
                    ValidateIssuerSigningKey = true,
                    ValidateLifetime = true,
                    ValidIssuer = jwtSettings.Issuer,
                    ValidAudience = jwtSettings.Audience,
                    IssuerSigningKey = new SymmetricSecurityKey(Encoding.UTF8.GetBytes(jwtSettings.Key)),
                    ClockSkew = TimeSpan.FromMinutes(1),
                    NameClaimType = ClaimTypes.NameIdentifier,
                    RoleClaimType = ClaimTypes.Role
                };
            })
            .AddJwtBearer(InternalAiAuthDefaults.AuthenticationScheme, options =>
            {
                options.MapInboundClaims = false;
                options.TokenValidationParameters = new TokenValidationParameters
                {
                    ValidateIssuer = true,
                    ValidateAudience = true,
                    ValidateIssuerSigningKey = true,
                    ValidateLifetime = true,
                    ValidIssuer = internalAiJwt.Issuer,
                    ValidAudience = internalAiJwt.Audience,
                    IssuerSigningKey = new SymmetricSecurityKey(Encoding.UTF8.GetBytes(internalAiJwt.Key)),
                    ClockSkew = TimeSpan.FromMinutes(1),
                    NameClaimType = ClaimTypes.NameIdentifier,
                    RoleClaimType = ClaimTypes.Role
                };
                options.Events = new JwtBearerEvents
                {
                    OnTokenValidated = context =>
                    {
                        var tokenUse = context.Principal?.FindFirst(InternalAiTokenService.TokenUseClaim)?.Value;
                        if (!string.Equals(tokenUse, InternalAiTokenService.TokenUseAiInternal, StringComparison.Ordinal))
                        {
                            context.Fail("Internal AI token requires token_use=ai_internal.");
                        }

                        return Task.CompletedTask;
                    }
                };
            });

        services.AddAuthorization(options =>
        {
            options.AddPolicy(InternalAiAuthDefaults.UserPolicy, policy =>
            {
                policy.AddAuthenticationSchemes(InternalAiAuthDefaults.AuthenticationScheme);
                policy.RequireAuthenticatedUser();
                policy.RequireRole(AppRoles.User);
                policy.RequireClaim(
                    InternalAiTokenService.TokenUseClaim,
                    InternalAiTokenService.TokenUseAiInternal);
            });
        });

        services.AddScoped<IApplicationDbContext>(provider => provider.GetRequiredService<ECommerceDbContext>());
        services.AddScoped<IIdentityService, IdentityService>();
        services.AddScoped<IJwtTokenService, JwtTokenService>();
        services.AddSingleton<IInternalAiTokenService, InternalAiTokenService>();
        services.AddHttpClient<IAiServiceClient, AiServiceClient>();
        services.AddScoped<IAiRunOwnershipService, AiRunOwnershipService>();

        return services;
    }
}
