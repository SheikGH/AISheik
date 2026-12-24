using ECommerce.Application.Abstractions;
using ECommerce.Application.Features.Orders;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Orders.Queries.GetCustomerOrders;

public record GetCustomerOrdersQuery : IRequest<PagedResult<OrderDto>>
{
    public Guid CustomerId { get; init; }

    public int Page { get; init; } = PaginationDefaults.DefaultPage;

    public int PageSize { get; init; } = PaginationDefaults.DefaultPageSize;
}

public sealed class GetCustomerOrdersQueryValidator : AbstractValidator<GetCustomerOrdersQuery>
{
    public GetCustomerOrdersQueryValidator()
    {
        RuleFor(query => query.CustomerId).NotEmpty();
        RuleFor(query => query.Page).GreaterThanOrEqualTo(1);
        RuleFor(query => query.PageSize).InclusiveBetween(1, PaginationDefaults.MaxPageSize);
    }
}

public sealed class GetCustomerOrdersQueryHandler : IRequestHandler<GetCustomerOrdersQuery, PagedResult<OrderDto>>
{
    private readonly IApplicationDbContext _db;

    public GetCustomerOrdersQueryHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public Task<PagedResult<OrderDto>> Handle(GetCustomerOrdersQuery request, CancellationToken cancellationToken)
    {
        return OrderReader.GetPageAsync(
            _db,
            request.Page,
            request.PageSize,
            request.CustomerId,
            status: null,
            cancellationToken);
    }
}
