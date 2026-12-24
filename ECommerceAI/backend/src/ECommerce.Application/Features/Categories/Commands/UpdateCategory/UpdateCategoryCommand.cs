using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Constants;
using ECommerce.Domain.Exceptions;
using FluentValidation;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Categories.Commands.UpdateCategory;

public record UpdateCategoryCommand : IRequest<CategoryDto>
{
    public int Id { get; init; }

    public string Name { get; init; } = string.Empty;

    public string? Description { get; init; }

    public bool IsActive { get; init; } = true;
}

public sealed class UpdateCategoryCommandValidator : AbstractValidator<UpdateCategoryCommand>
{
    public UpdateCategoryCommandValidator()
    {
        RuleFor(command => command.Id).GreaterThan(0);
        RuleFor(command => command.Name).NotEmpty().MaximumLength(FieldLengths.CategoryName);
        RuleFor(command => command.Description).MaximumLength(FieldLengths.CategoryDescription);
    }
}

public sealed class UpdateCategoryCommandHandler : IRequestHandler<UpdateCategoryCommand, CategoryDto>
{
    private readonly IApplicationDbContext _db;

    public UpdateCategoryCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<CategoryDto> Handle(UpdateCategoryCommand request, CancellationToken cancellationToken)
    {
        var category = await _db.Categories
            .FirstOrDefaultAsync(item => item.Id == request.Id, cancellationToken);

        if (category is null)
            throw new NotFoundException($"Category {request.Id} was not found.");

        var name = request.Name.Trim();
        var duplicate = await _db.Categories.AnyAsync(
            item => item.Id != request.Id && item.Name == name,
            cancellationToken);

        if (duplicate)
            throw new ConflictException("A category with this name already exists.");

        if (category.IsActive && !request.IsActive)
            await EnsureNoActiveProductsAsync(category.Id, cancellationToken);

        category.Update(name, request.Description, request.IsActive);
        await _db.SaveChangesAsync(cancellationToken);

        return await _db.Categories
            .AsNoTracking()
            .Where(item => item.Id == category.Id)
            .Select(CategoryMapper.Projection)
            .FirstAsync(cancellationToken);
    }

    private async Task EnsureNoActiveProductsAsync(int categoryId, CancellationToken cancellationToken)
    {
        var hasActiveProducts = await _db.Products.AnyAsync(
            product => product.CategoryId == categoryId && product.IsActive,
            cancellationToken);

        if (hasActiveProducts)
            throw new ConflictException("Category cannot be deactivated while it has active products.");
    }
}
