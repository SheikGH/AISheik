import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { environment } from '../../../environments/environment';
import { CategoryService } from './category.service';

describe('CategoryService', () => {
  let service: CategoryService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });

    service = TestBed.inject(CategoryService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('loads active categories', () => {
    service.getAll(true).subscribe();

    const req = httpMock.expectOne(
      (request) =>
        request.url === `${environment.apiBaseUrl}/categories` &&
        request.params.get('isActive') === 'true',
    );

    expect(req.request.method).toBe('GET');
    req.flush([]);
  });

  it('loads a category by id', () => {
    service.getById(5).subscribe();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/categories/5`);
    expect(req.request.method).toBe('GET');
    req.flush({
      id: 5,
      name: 'Electronics',
      description: null,
      isActive: true,
      createdDate: '2026-01-01T00:00:00Z',
    });
  });
});
