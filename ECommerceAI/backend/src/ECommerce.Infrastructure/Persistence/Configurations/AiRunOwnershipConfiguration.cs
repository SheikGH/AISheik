using ECommerce.Domain.Constants;
using ECommerce.Domain.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Metadata.Builders;

namespace ECommerce.Infrastructure.Persistence.Configurations;

public class AiRunOwnershipConfiguration : IEntityTypeConfiguration<AiRunOwnership>
{
    public void Configure(EntityTypeBuilder<AiRunOwnership> builder)
    {
        builder.ToTable("AiRunOwnerships");

        builder.HasKey(ownership => ownership.Id);

        builder.Property(ownership => ownership.RunId)
            .HasMaxLength(FieldLengths.AiRunId)
            .IsRequired();

        builder.Property(ownership => ownership.UserId)
            .IsRequired();

        builder.Property(ownership => ownership.ConversationId)
            .HasMaxLength(FieldLengths.AiConversationId);

        builder.Property(ownership => ownership.CreatedAtUtc)
            .IsRequired();

        builder.HasIndex(ownership => ownership.RunId)
            .IsUnique();

        builder.HasIndex(ownership => ownership.UserId);
    }
}
