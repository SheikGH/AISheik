import { HttpClient, provideHttpClient, withInterceptors } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { AuthService } from '../services/auth.service';
import { authInterceptor } from './auth.interceptor';

describe('authInterceptor', () => {
  let http: HttpClient;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(withInterceptors([authInterceptor])),
        provideHttpClientTesting(),
        // A logged-in customer: the interceptor has a token it could send
        { provide: AuthService, useValue: { getToken: () => 'customer-login-token' } },
      ],
    });

    http = TestBed.inject(HttpClient);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('sends the login token to the ASP.NET API', () => {
    http.get('http://localhost:5006/api/products').subscribe();

    const req = httpMock.expectOne('http://localhost:5006/api/products');
    expect(req.request.headers.get('Authorization')).toBe('Bearer customer-login-token');
    req.flush({});
  });

  it('sends the login token to the ASP.NET AI chat route', () => {
    http.post('http://localhost:5006/api/ai/chat', {}).subscribe();

    const req = httpMock.expectOne('http://localhost:5006/api/ai/chat');
    expect(req.request.headers.get('Authorization')).toBe('Bearer customer-login-token');
    req.flush({});
  });

  it('sends the login token to the ASP.NET knowledge route', () => {
    http.post('http://localhost:5006/api/knowledge/ask', { question: 'Hi' }).subscribe();

    const req = httpMock.expectOne('http://localhost:5006/api/knowledge/ask');
    expect(req.request.headers.get('Authorization')).toBe('Bearer customer-login-token');
    req.flush({});
  });
});
