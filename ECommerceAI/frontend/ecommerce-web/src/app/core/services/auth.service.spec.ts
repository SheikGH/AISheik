import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { environment } from '../../../environments/environment';
import { AUTH_STORAGE_KEY } from '../config/app.constants';
import { AuthService } from './auth.service';

describe('AuthService', () => {
  let service: AuthService;
  let httpMock: HttpTestingController;

  const authResponse = {
    userId: '11111111-1111-1111-1111-111111111111',
    email: 'user@example.com',
    fullName: 'Test User',
    roles: ['User'],
    token: 'token-value',
    expiresAtUtc: new Date(Date.now() + 60_000).toISOString(),
  };

  beforeEach(() => {
    localStorage.clear();
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });

    service = TestBed.inject(AuthService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('stores and clears a session', () => {
    service.setSession(authResponse);

    expect(service.isAuthenticated()).toBe(true);
    expect(service.isUser()).toBe(true);
    expect(service.isAdmin()).toBe(false);
    expect(service.getToken()).toBe('token-value');
    expect(localStorage.getItem(AUTH_STORAGE_KEY)).toContain('token-value');

    service.logout();

    expect(service.isAuthenticated()).toBe(false);
    expect(service.getToken()).toBeNull();
    expect(localStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
  });

  it('rejects expired sessions', () => {
    service.setSession({
      ...authResponse,
      token: 'expired-token',
      expiresAtUtc: new Date(Date.now() - 60_000).toISOString(),
    });

    expect(service.isAuthenticated()).toBe(false);
    expect(service.getToken()).toBeNull();
  });

  it('logs in and persists the JWT session', () => {
    service.login({ email: 'user@example.com', password: 'Password1' }).subscribe();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/auth/login`);
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ email: 'user@example.com', password: 'Password1' });
    req.flush(authResponse);

    expect(service.isAuthenticated()).toBe(true);
    expect(service.getToken()).toBe('token-value');
    expect(service.isUser()).toBe(true);
  });

  it('registers and persists the JWT session', () => {
    service
      .register({
        email: 'user@example.com',
        password: 'Password1',
        fullName: 'Test User',
      })
      .subscribe();

    const req = httpMock.expectOne(`${environment.apiBaseUrl}/auth/register`);
    expect(req.request.method).toBe('POST');
    req.flush(authResponse);

    expect(service.fullName()).toBe('Test User');
    expect(service.isAuthenticated()).toBe(true);
  });

  it('treats admin sessions separately from user shopping', () => {
    service.setSession({
      ...authResponse,
      roles: ['Admin'],
    });

    expect(service.isAdmin()).toBe(true);
    expect(service.isUser()).toBe(false);
    expect(service.homePath()).toBe('/admin');
  });
});
