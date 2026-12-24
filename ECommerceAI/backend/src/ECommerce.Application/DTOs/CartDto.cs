namespace ECommerce.Application.DTOs;

public class CartDto
{
    public int Id { get; set; }

    public Guid CustomerId { get; set; }

    public DateTime CreatedDate { get; set; }

    public DateTime? UpdatedDate { get; set; }

    public decimal Total { get; set; }

    public List<CartItemDto> Items { get; set; } = [];
}
