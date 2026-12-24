using FluentValidation.Results;

namespace ECommerce.Application.Common.Exceptions;

public sealed class RequestValidationException : Exception
{
    public RequestValidationException(IEnumerable<ValidationFailure> failures)
        : base("One or more validation errors occurred.")
    {
        Errors = failures
            .GroupBy(failure => string.IsNullOrWhiteSpace(failure.PropertyName) ? string.Empty : failure.PropertyName)
            .ToDictionary(
                group => group.Key,
                group => group.Select(failure => failure.ErrorMessage).Distinct().ToArray());
    }

    public IDictionary<string, string[]> Errors { get; }
}
