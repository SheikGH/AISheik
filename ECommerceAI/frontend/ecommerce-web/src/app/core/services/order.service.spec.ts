import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { environment } from '../../../environments/environment';
import { OrderService } from './order.service';

describe('OrderService', () => {
  let service: OrderService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });

    service = TestBed.inject(OrderService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('loads customer orders', () => {
    service.getMyOrders({ page: 1, pageSize: 10 }).subscribe();

    const req = httpMock.expectOne(
      (request) =>
        request.url === `${environment.apiBaseUrl}/orders/customer` &&
        request.params.get('page') === '1' &&
        request.params.get('pageSize') === '10',
    );

    expect(req.request.method).toBe('GET');
    req.flush({ items: [], page: 1, pageSize: 10, totalCount: 0, totalPages: 0 });
  });

  it('creates an order from cart', () => {
    service.createFromCart().subscribe();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/orders`);
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({});
    req.flush({
      id: 9,
      customerId: '11111111-1111-1111-1111-111111111111',
      orderDate: '2026-01-01T00:00:00Z',
      status: 'Pending',
      subtotal: 20,
      total: 20,
      items: [],
    });
  });

  it('loads order by id', () => {
    service.getById(9).subscribe();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/orders/9`);
    expect(req.request.method).toBe('GET');
    req.flush({
      id: 9,
      customerId: '11111111-1111-1111-1111-111111111111',
      orderDate: '2026-01-01T00:00:00Z',
      status: 'Pending',
      subtotal: 20,
      total: 20,
      items: [],
    });
  });
});
