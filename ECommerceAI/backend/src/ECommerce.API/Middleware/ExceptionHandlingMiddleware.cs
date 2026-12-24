using ECommerce.Application.Common.Exceptions;
using ECommerce.Domain.Exceptions;

namespace ECommerce.API.Middleware;

public class ExceptionHandlingMiddleware
{
    private readonly RequestDelegate _next;
    private readonly ILogger<ExceptionHandlingMiddleware> _logger;

    public ExceptionHandlingMiddleware(RequestDelegate next, ILogger<ExceptionHandlingMiddleware> logger)
    {
        _next = next;
        _logger = logger;
    }

    public async Task InvokeAsync(HttpContext context)
    {
        try
        {
            await _next(context);
        }
        catch (Exception exception) when (!context.Response.HasStarted)
        {
            switch (exception)
            {
                case RequestValidationException validationException:
                    await Results.ValidationProblem(
                        validationException.Errors,
                        statusCode: StatusCodes.Status400BadRequest,
                        title: "One or more validation errors occurred.",
                        instance: context.Request.Path,
                        extensions: Trace(context))
                        .ExecuteAsync(context);
                    break;

                case NotFoundException notFoundException:
                    await WriteProblemAsync(
                        context,
                        StatusCodes.Status404NotFound,
                        "Resource not found",
                        notFoundException.Message);
                    break;

                case UnauthorizedException unauthorizedException:
                    await WriteProblemAsync(
                        context,
                        StatusCodes.Status401Unauthorized,
                        "Unauthorized",
                        unauthorizedException.Message);
                    break;

                case ServiceUnavailableException unavailableException:
                    _logger.LogWarning(unavailableException, "Downstream service unavailable");
                    await WriteProblemAsync(
                        context,
                        StatusCodes.Status503ServiceUnavailable,
                        "Service unavailable",
                        unavailableException.Message);
                    break;

                case ConflictException conflictException:
                    _logger.LogWarning(conflictException, "Request conflict");
                    await WriteProblemAsync(
                        context,
                        StatusCodes.Status409Conflict,
                        "Conflict",
                        conflictException.Message);
                    break;

                default:
                    _logger.LogError(
                        exception,
                        "Unhandled exception | category=unexpected correlation={CorrelationId}",
                        context.TraceIdentifier);
                    await WriteProblemAsync(
                        context,
                        StatusCodes.Status500InternalServerError,
                        "An unexpected error occurred.",
                        "An unexpected error occurred.");
                    break;
            }
        }
    }

    private static Task WriteProblemAsync(HttpContext context, int statusCode, string title, string detail)
    {
        return Results.Problem(
            title: title,
            detail: detail,
            statusCode: statusCode,
            instance: context.Request.Path,
            extensions: Trace(context))
            .ExecuteAsync(context);
    }

    private static Dictionary<string, object?> Trace(HttpContext context) =>
        new()
        {
            ["traceId"] = context.TraceIdentifier
        };
}
