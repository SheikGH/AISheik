using ECommerce.Application.Abstractions;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Products.Queries.GetProducts;

public record GetProductsQuery : IRequest<PagedResult<ProductDto>>
{
    public int Page { get; init; } = PaginationDefaults.DefaultPage;

    public int PageSize { get; init; } = PaginationDefaults.DefaultPageSize;

    public string? Search { get; init; }

    public int? CategoryId { get; init; }

    public bool? IsActive { get; init; }
}

public sealed class GetProductsQueryValidator : AbstractValidator<GetProductsQuery>
{
    public GetProductsQueryValidator()
    {
        RuleFor(query => query.Page).GreaterThanOrEqualTo(1);
        RuleFor(query => query.PageSize).InclusiveBetween(1, PaginationDefaults.MaxPageSize);
        RuleFor(query => query.CategoryId).GreaterThan(0).When(query => query.CategoryId.HasValue);
    }
}

public sealed class GetProductsQueryHandler : IRequestHandler<GetProductsQuery, PagedResult<ProductDto>>
{
    private readonly IApplicationDbContext _db;

    public GetProductsQueryHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public Task<PagedResult<ProductDto>> Handle(GetProductsQuery request, CancellationToken cancellationToken)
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
