using ECommerce.Domain.Exceptions;

namespace ECommerce.Domain.Entities;

public class Product
{
    public int Id { get; set; }

    public string Name { get; set; } = string.Empty;

    public string? Description { get; set; }

    public decimal Price { get; set; }

    public int StockQuantity { get; set; }

    public int CategoryId { get; set; }

    public string? ImageUrl { get; set; }

    public DateTime CreatedDate { get; set; }

    public DateTime? UpdatedDate { get; set; }

    public bool IsActive { get; set; } = true;

    public Category? Category { get; set; }

    public void UpdateDetails(
        string name,
        string? description,
        decimal price,
        int stockQuantity,
        int categoryId,
        string? imageUrl,
        bool isActive)
    {
        if (price <= 0)
            throw new ConflictException("Price must be greater than zero.");

        if (stockQuantity < 0)
            throw new ConflictException("Stock quantity cannot be negative.");

        Name = name.Trim();
        Description = string.IsNullOrWhiteSpace(description) ? null : description.Trim();
        Price = price;
        StockQuantity = stockQuantity;
        CategoryId = categoryId;
        ImageUrl = string.IsNullOrWhiteSpace(imageUrl) ? null : imageUrl.Trim();
        IsActive = isActive;
        UpdatedDate = DateTime.UtcNow;
    }

    public void Deactivate()
    {
        IsActive = false;
        UpdatedDate = DateTime.UtcNow;
    }

    public void DecreaseStock(int quantity)
    {
        if (quantity <= 0)
            throw new ConflictException("Quantity must be at least 1.");

        if (StockQuantity < quantity)
            throw new ConflictException($"Insufficient stock for '{Name}'. Available: {StockQuantity}.");

        StockQuantity -= quantity;
        UpdatedDate = DateTime.UtcNow;
    }

    public void IncreaseStock(int quantity)
    {
        if (quantity <= 0)
            throw new ConflictException("Quantity must be at least 1.");

        StockQuantity += quantity;
        UpdatedDate = DateTime.UtcNow;
    }
}
