import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { Product } from '../../../core/models';
import { ProductCard } from './product-card';

describe('ProductCard', () => {
  let fixture: ComponentFixture<ProductCard>;

  const product: Product = {
    id: 7,
    name: 'Wireless Mouse',
    description: 'Ergonomic mouse',
    price: 29.99,
    stockQuantity: 12,
    categoryId: 2,
    categoryName: 'Accessories',
    imageUrl: null,
    createdDate: '2026-01-01T00:00:00Z',
    updatedDate: null,
    isActive: true,
  };

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ProductCard],
      providers: [provideRouter([])],
    }).compileComponents();

    fixture = TestBed.createComponent(ProductCard);
    fixture.componentInstance.product = product;
    fixture.detectChanges();
  });

  it('renders product name and category', () => {
    const text = fixture.nativeElement.textContent as string;
    expect(text).toContain('Wireless Mouse');
    expect(text).toContain('Accessories');
  });
});
