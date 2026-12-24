import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { environment } from '../../../environments/environment';
import { ProductService } from './product.service';

describe('ProductService', () => {
  let service: ProductService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });

    service = TestBed.inject(ProductService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('loads paged products with query params', () => {
    service
      .getProducts({ page: 2, pageSize: 8, categoryId: 3, isActive: true, search: 'phone' })
      .subscribe();

    const req = httpMock.expectOne(
      (request) =>
        request.url === `${environment.apiBaseUrl}/products` &&
        request.params.get('page') === '2' &&
        request.params.get('pageSize') === '8' &&
        request.params.get('categoryId') === '3' &&
        request.params.get('isActive') === 'true' &&
        request.params.get('search') === 'phone',
    );

    expect(req.request.method).toBe('GET');
    req.flush({ items: [], page: 2, pageSize: 8, totalCount: 0, totalPages: 0 });
  });

  it('loads a product by id', () => {
    service.getById(12).subscribe();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/products/12`);
    expect(req.request.method).toBe('GET');
    req.flush({
      id: 12,
      name: 'Sample',
      description: null,
      price: 10,
      stockQuantity: 1,
      categoryId: 1,
      categoryName: 'Cat',
      imageUrl: null,
      createdDate: '2026-01-01T00:00:00Z',
      updatedDate: null,
      isActive: true,
    });
  });

  it('searches products through the search endpoint', () => {
    service.searchProducts({ search: 'laptop', page: 1, pageSize: 10 }).subscribe();

    const req = httpMock.expectOne(
      (request) =>
        request.url === `${environment.apiBaseUrl}/products/search` &&
        request.params.get('search') === 'laptop',
    );

    expect(req.request.method).toBe('GET');
    req.flush({ items: [], page: 1, pageSize: 10, totalCount: 0, totalPages: 0 });
  });
});
