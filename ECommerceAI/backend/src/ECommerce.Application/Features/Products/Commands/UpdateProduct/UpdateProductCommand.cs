using ECommerce.Application.Abstractions;
using ECommerce.Application.DTOs;
using ECommerce.Domain.Constants;
using ECommerce.Domain.Exceptions;
using FluentValidation;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace ECommerce.Application.Features.Products.Commands.UpdateProduct;

public record UpdateProductCommand : IRequest<ProductDto>
{
    public int Id { get; init; }

    public string Name { get; init; } = string.Empty;

    public string? Description { get; init; }

    public decimal Price { get; init; }

    public int StockQuantity { get; init; }

    public int CategoryId { get; init; }

    public string? ImageUrl { get; init; }

    public bool IsActive { get; init; } = true;
}

public sealed class UpdateProductCommandValidator : AbstractValidator<UpdateProductCommand>
{
    public UpdateProductCommandValidator()
    {
        RuleFor(command => command.Id).GreaterThan(0);
        RuleFor(command => command.Name).NotEmpty().MaximumLength(FieldLengths.ProductName);
        RuleFor(command => command.Description).MaximumLength(FieldLengths.ProductDescription);
        RuleFor(command => command.Price).GreaterThan(0);
        RuleFor(command => command.StockQuantity).GreaterThanOrEqualTo(0);
        RuleFor(command => command.CategoryId).GreaterThan(0);
        RuleFor(command => command.ImageUrl).MaximumLength(FieldLengths.ImageUrl);
    }
}

public sealed class UpdateProductCommandHandler : IRequestHandler<UpdateProductCommand, ProductDto>
{
    private readonly IApplicationDbContext _db;

    public UpdateProductCommandHandler(IApplicationDbContext db)
    {
        _db = db;
    }

    public async Task<ProductDto> Handle(UpdateProductCommand request, CancellationToken cancellationToken)
    {
        var product = await _db.Products
            .FirstOrDefaultAsync(item => item.Id == request.Id, cancellationToken);

        if (product is null)
            throw new NotFoundException($"Product {request.Id} was not found.");

        var category = await _db.Categories
            .AsNoTracking()
            .FirstOrDefaultAsync(item => item.Id == request.CategoryId, cancellationToken);

        if (category is null)
            throw new NotFoundException($"Category {request.CategoryId} was not found.");

        if (!category.IsActive)
            throw new ConflictException("Category is not active.");

        product.UpdateDetails(
            request.Name,
            request.Description,
            request.Price,
            request.StockQuantity,
            category.Id,
            request.ImageUrl,
            request.IsActive);

        await _db.SaveChangesAsync(cancellationToken);

        return await _db.Products
            .AsNoTracking()
            .Where(item => item.Id == product.Id)
            .Select(ProductMapper.Projection)
            .FirstAsync(cancellationToken);
    }
}
