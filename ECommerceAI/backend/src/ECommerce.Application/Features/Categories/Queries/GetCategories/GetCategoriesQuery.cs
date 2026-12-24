using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Categories.Queries.GetCategories;

public record GetCategoriesQuery : IRequest<IReadOnlyList<CategoryDto>>
{
    public bool? IsActive { get; init; }
}

public sealed class GetCategoriesQueryHandler : IRequestHandler<GetCategoriesQuery, IReadOnlyList<CategoryDto>>
{
    private readonly IApplicationDbContext _db;

    public GetCategoriesQueryHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<IReadOnlyList<CategoryDto>> Handle(GetCategoriesQuery request, CancellationToken cancellationToken)
    {
        var categories = _db.Categories.AsNoTracking().AsQueryable();

        if (request.IsActive.HasValue)
            categories = categories.Where(category => category.IsActive == request.IsActive.Value);

        return await categories
            .OrderBy(category => category.Name)
            .Select(CategoryMapper.Projection)
            .ToListAsync(cancellationToken);
    }
}
