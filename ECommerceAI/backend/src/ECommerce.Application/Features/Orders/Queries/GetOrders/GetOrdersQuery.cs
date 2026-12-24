using ECommerce.Application.Abstractions;
using ECommerce.Application.Features.Orders;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Enums;
using FluentValidation;
using MediatR;

namespace ECommerce.Application.Features.Orders.Queries.GetOrders;

public record GetOrdersQuery : IRequest<PagedResult<OrderDto>>
{
    public int Page { get; init; } = PaginationDefaults.DefaultPage;

    public int PageSize { get; init; } = PaginationDefaults.DefaultPageSize;

    public OrderStatus? Status { get; init; }
}

public sealed class GetOrdersQueryValidator : AbstractValidator<GetOrdersQuery>
{
    public GetOrdersQueryValidator()
    {
        RuleFor(query => query.Page).GreaterThanOrEqualTo(1);
        RuleFor(query => query.PageSize).InclusiveBetween(1, PaginationDefaults.MaxPageSize);
        RuleFor(query => query.Status).IsInEnum().When(query => query.Status.HasValue);
    }
}

public sealed class GetOrdersQueryHandler : IRequestHandler<GetOrdersQuery, PagedResult<OrderDto>>
{
    private readonly IApplicationDbContext _db;

    public GetOrdersQueryHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public Task<PagedResult<OrderDto>> Handle(GetOrdersQuery request, CancellationToken cancellationToken)
    {
        return OrderReader.GetPageAsync(
            _db,
            request.Page,
            request.PageSize,
            customerId: null,
            request.Status,
            cancellationToken);
    }
}
