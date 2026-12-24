using System.Linq.Expressions;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Entities;

namespace ECommerce.Application.Features.Categories;

internal static class CategoryMapper
{
    public static readonly Expression<Func<Category, CategoryDto>> Projection = category => new CategoryDto
    {
        Id = category.Id,
        Name = category.Name,
        Description = category.Description,
        IsActive = category.IsActive,
        CreatedDate = category.CreatedDate
    };
}
