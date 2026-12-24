using System.Linq.Expressions;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Entities;

namespace ECommerce.Application.Features.Products;

internal static class ProductMapper
{
    public static readonly Expression<Func<Product, ProductDto>> Projection = product => new ProductDto
    {
        Id = product.Id,
        Name = product.Name,
        Description = product.Description,
        Price = product.Price,
        StockQuantity = product.StockQuantity,
        CategoryId = product.CategoryId,
        CategoryName = product.Category != null ? product.Category.Name : null,
        ImageUrl = product.ImageUrl,
        CreatedDate = product.CreatedDate,
        UpdatedDate = product.UpdatedDate,
        IsActive = product.IsActive
    };

    private static readonly Func<Product, ProductDto> Map = Projection.Compile();

    public static ProductDto ToDto(Product product) => Map(product);
}
