using ECommerce.Application.Abstractions;
using ECommerce.Application.Common;
using ECommerce.Application.DTOs;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Products;

internal static class ProductReader
{
    public static async Task<PagedResult<ProductDto>> GetPageAsync(
        IApplicationDbContext db,
        int page,
        int pageSize,
        string? search,
        int? categoryId,
        bool? isActive,
        CancellationToken cancellationToken)
    {
        var products = db.Products.AsNoTracking().AsQueryable();

        if (!string.IsNullOrWhiteSpace(search))
        {
            var term = search.Trim().ToLower();
            products = products.Where(product =>
                product.Name.ToLower().Contains(term) ||
                (product.Description != null && product.Description.ToLower().Contains(term)));
        }

        if (categoryId.HasValue)
            products = products.Where(product => product.CategoryId == categoryId.Value);

        if (isActive.HasValue)
            products = products.Where(product => product.IsActive == isActive.Value);

        var totalCount = await products.CountAsync(cancellationToken);

        var items = await products
            .OrderBy(product => product.Name)
            .Skip((page - 1) * pageSize)
            .Take(pageSize)
            .Select(ProductMapper.Projection)
            .ToListAsync(cancellationToken);

        return PagedResult<ProductDto>.Create(items, page, pageSize, totalCount);
    }
}
