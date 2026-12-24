using ECommerce.Application.Features.Products.Queries.SearchProducts;
using FluentAssertions;

namespace ECommerce.Application.UnitTests;

public class SearchProductsQueryValidatorTests
{
    private readonly SearchProductsQueryValidator _validator = new();

    [Fact]
    public async Task Empty_search_fails()
    {
        var result = await _validator.ValidateAsync(new SearchProductsQuery
        {
            Search = " "
        });

        result.IsValid.Should().BeFalse();
    }

    [Fact]
    public async Task Valid_search_passes()
    {
        var result = await _validator.ValidateAsync(new SearchProductsQuery
        {
            Search = "laptop",
            Page = 1,
            PageSize = 10
        });

        result.IsValid.Should().BeTrue();
    }
}
