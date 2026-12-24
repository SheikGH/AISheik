using ECommerce.Application.Abstractions;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Products.Queries.SearchProducts;

public record SearchProductsQuery : IRequest<PagedResult<ProductDto>>
{
    public string Search { get; init; } = string.Empty;

    public int? CategoryId { get; init; }

    public bool? IsActive { get; init; }

    public int Page { get; init; } = PaginationDefaults.DefaultPage;

    public int PageSize { get; init; } = PaginationDefaults.DefaultPageSize;
}

public sealed class SearchProductsQueryValidator : AbstractValidator<SearchProductsQuery>
{
    public SearchProductsQueryValidator()
    {
        RuleFor(query => query.Search).NotEmpty().MaximumLength(200);
        RuleFor(query => query.Page).GreaterThanOrEqualTo(1);
        RuleFor(query => query.PageSize).InclusiveBetween(1, PaginationDefaults.MaxPageSize);
        RuleFor(query => query.CategoryId).GreaterThan(0).When(query => query.CategoryId.HasValue);
    }
}

public sealed class SearchProductsQueryHandler : IRequestHandler<SearchProductsQuery, PagedResult<ProductDto>>
{
    private readonly IApplicationDbContext _db;

    public SearchProductsQueryHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public Task<PagedResult<ProductDto>> Handle(SearchProductsQuery request, CancellationToken cancellationToken)
    {
        return ProductReader.GetPageAsync(
            _db,
            request.Page,
            request.PageSize,
            request.Search,
            request.CategoryId,
            request.IsActive,
            cancellationToken);
    }
}
