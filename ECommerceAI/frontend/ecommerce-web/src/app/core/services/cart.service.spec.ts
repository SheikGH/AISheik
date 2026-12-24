import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { environment } from '../../../environments/environment';
import { CartService } from './cart.service';

describe('CartService', () => {
  let service: CartService;
  let httpMock: HttpTestingController;

  const cart = {
    id: 1,
    customerId: '11111111-1111-1111-1111-111111111111',
    createdDate: '2026-01-01T00:00:00Z',
    updatedDate: null,
    total: 20,
    items: [
      {
        id: 1,
        productId: 5,
        productName: 'Phone',
        unitPrice: 10,
        quantity: 2,
        lineTotal: 20,
        imageUrl: null,
        stockQuantity: 8,
        isProductActive: true,
      },
    ],
  };

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });

    service = TestBed.inject(CartService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('loads cart and exposes item count', () => {
    service.getCart().subscribe();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/cart`);
    expect(req.request.method).toBe('GET');
    req.flush(cart);

    expect(service.itemCount()).toBe(2);
    expect(service.isEmpty()).toBe(false);
  });

  it('adds an item', () => {
    service.addItem({ productId: 5, quantity: 1 }).subscribe();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/cart/items`);
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ productId: 5, quantity: 1 });
    req.flush(cart);
  });

  it('updates and removes items', () => {
    service.updateItem(5, { quantity: 3 }).subscribe();
    httpMock.expectOne(`${environment.apiBaseUrl}/cart/items/5`).flush(cart);

    service.removeItem(5).subscribe();
    httpMock.expectOne(`${environment.apiBaseUrl}/cart/items/5`).flush(null);
  });
});
