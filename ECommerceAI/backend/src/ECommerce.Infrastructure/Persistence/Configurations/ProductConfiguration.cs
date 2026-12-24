using ECommerce.Domain.Constants;
using ECommerce.Domain.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Metadata.Builders;

namespace ECommerce.Infrastructure.Persistence.Configurations;

public class ProductConfiguration : IEntityTypeConfiguration<Product>
{
    public void Configure(EntityTypeBuilder<Product> builder)
    {
        builder.ToTable("Products");

        builder.HasKey(product => product.Id);

        builder.Property(product => product.Name)
            .HasMaxLength(FieldLengths.ProductName)
            .IsRequired();

        builder.Property(product => product.Description)
            .HasMaxLength(FieldLengths.ProductDescription);

        builder.Property(product => product.Price)
            .HasPrecision(18, 2);

        builder.Property(product => product.ImageUrl)
            .HasMaxLength(FieldLengths.ImageUrl);

        builder.Property(product => product.IsActive)
            .HasDefaultValue(true);

        builder.Property(product => product.CreatedDate)
            .IsRequired();

        builder.HasOne(product => product.Category)
            .WithMany(category => category.Products)
            .HasForeignKey(product => product.CategoryId)
            .OnDelete(DeleteBehavior.Restrict);

        builder.HasIndex(product => product.CategoryId);
        builder.HasIndex(product => product.Name);

        builder.HasData(
            new Product
            {
                Id = 1,
                Name = "Laptop",
                Description = "14-inch laptop for work and study",
                Price = 2500m,
                StockQuantity = 10,
                CategoryId = 1,
                ImageUrl = "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?auto=format&fit=crop&w=800&q=80",
                CreatedDate = CategoryConfiguration.SeedDate,
                IsActive = true
            },
            new Product
            {
                Id = 2,
                Name = "Mobile",
                Description = "Smartphone with a dual camera",
                Price = 1500m,
                StockQuantity = 25,
                CategoryId = 1,
                ImageUrl = "https://images.unsplash.com/photo-1511707171634-5f897ff02aa9?auto=format&fit=crop&w=800&q=80",
                CreatedDate = CategoryConfiguration.SeedDate,
                IsActive = true
            },
            new Product
            {
                Id = 3,
                Name = "Headphones",
                Description = "Wireless over-ear headphones",
                Price = 199.99m,
                StockQuantity = 40,
                CategoryId = 1,
                ImageUrl = "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?auto=format&fit=crop&w=800&q=80",
                CreatedDate = CategoryConfiguration.SeedDate,
                IsActive = true
            },
            new Product
            {
                Id = 4,
                Name = "T-Shirt",
                Description = "Cotton crew-neck t-shirt",
                Price = 29.99m,
                StockQuantity = 100,
                CategoryId = 2,
                ImageUrl = "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?auto=format&fit=crop&w=800&q=80",
                CreatedDate = CategoryConfiguration.SeedDate,
                IsActive = true
            },
            new Product
            {
                Id = 5,
                Name = "Novel",
                Description = "Paperback fiction novel",
                Price = 14.50m,
                StockQuantity = 60,
                CategoryId = 3,
                ImageUrl = "https://images.unsplash.com/photo-1544947950-fa07a98d237f?auto=format&fit=crop&w=800&q=80",
                CreatedDate = CategoryConfiguration.SeedDate,
                IsActive = true
            });
    }
}
