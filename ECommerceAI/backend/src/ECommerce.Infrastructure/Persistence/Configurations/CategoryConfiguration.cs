using ECommerce.Domain.Constants;
using ECommerce.Domain.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Metadata.Builders;

namespace ECommerce.Infrastructure.Persistence.Configurations;

public class CategoryConfiguration : IEntityTypeConfiguration<Category>
{
    public static readonly DateTime SeedDate = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);

    public void Configure(EntityTypeBuilder<Category> builder)
    {
        builder.ToTable("Categories");

        builder.HasKey(category => category.Id);

        builder.Property(category => category.Name)
            .HasMaxLength(FieldLengths.CategoryName)
            .IsRequired();

        builder.Property(category => category.Description)
            .HasMaxLength(FieldLengths.CategoryDescription);

        builder.Property(category => category.IsActive)
            .HasDefaultValue(true);

        builder.Property(category => category.CreatedDate)
            .IsRequired();

        builder.HasIndex(category => category.Name)
            .IsUnique();

        builder.HasData(
            new Category
            {
                Id = 1,
                Name = "Electronics",
                Description = "Devices and accessories",
                IsActive = true,
                CreatedDate = SeedDate
            },
            new Category
            {
                Id = 2,
                Name = "Clothing",
                Description = "Apparel and fashion",
                IsActive = true,
                CreatedDate = SeedDate
            },
            new Category
            {
                Id = 3,
                Name = "Books",
                Description = "Books and reading",
                IsActive = true,
                CreatedDate = SeedDate
            });
    }
}
