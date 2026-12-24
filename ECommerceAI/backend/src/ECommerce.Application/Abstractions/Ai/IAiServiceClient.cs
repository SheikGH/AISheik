namespace ECommerce.Application.Abstractions.Ai;

public interface IAiServiceClient
{
    Task<AiProxyResult> SendAsync(
        string method,
        string relativePath,
        Stream? requestBody,
        string? contentType,
        IReadOnlyDictionary<string, string>? query,
        AiCallerContext caller,
        CancellationToken cancellationToken);
}
