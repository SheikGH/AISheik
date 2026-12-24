import { HttpClient } from '@angular/common/http';
import { Injectable, computed, inject, signal } from '@angular/core';
import { Observable, tap } from 'rxjs';
import { environment } from '../../../environments/environment';
import { AUTH_STORAGE_KEY } from '../config/app.constants';
import { AppRoles } from '../config/roles';
import { AuthResponse, AuthSession, LoginRequest, RegisterRequest } from '../models';

@Injectable({ providedIn: 'root' })
export class AuthService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = `${environment.apiBaseUrl}/auth`;
  private readonly sessionSignal = signal<AuthSession | null>(this.readStoredSession());

  readonly session = this.sessionSignal.asReadonly();
  readonly isAuthenticated = computed(() => this.hasValidSession(this.sessionSignal()));
  readonly fullName = computed(() => this.sessionSignal()?.fullName ?? null);
  readonly roles = computed(() => this.sessionSignal()?.roles ?? []);
  readonly isAdmin = computed(() => this.roles().includes(AppRoles.Admin));
  readonly isUser = computed(() => this.roles().includes(AppRoles.User));

  login(request: LoginRequest): Observable<AuthResponse> {
    return this.http
      .post<AuthResponse>(`${this.baseUrl}/login`, request)
      .pipe(tap((response) => this.setSession(response)));
  }

  register(request: RegisterRequest): Observable<AuthResponse> {
    return this.http
      .post<AuthResponse>(`${this.baseUrl}/register`, request)
      .pipe(tap((response) => this.setSession(response)));
  }

  getToken(): string | null {
    const session = this.sessionSignal();
    return this.hasValidSession(session) ? session!.token : null;
  }

  setSession(auth: AuthResponse): void {
    const session: AuthSession = {
      userId: auth.userId,
      email: auth.email,
      fullName: auth.fullName,
      roles: auth.roles ?? [],
      token: auth.token,
      expiresAtUtc: auth.expiresAtUtc,
    };

    localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(session));
    this.sessionSignal.set(session);
  }

  logout(): void {
    localStorage.removeItem(AUTH_STORAGE_KEY);
    this.sessionSignal.set(null);
  }

  homePath(): string {
    return this.isAdmin() ? '/admin' : '/';
  }

  private readStoredSession(): AuthSession | null {
    try {
      const raw = localStorage.getItem(AUTH_STORAGE_KEY);
      if (!raw) {
        return null;
      }

      const parsed = JSON.parse(raw) as AuthSession;
      if (!parsed.roles) {
        parsed.roles = [];
      }

      return this.hasValidSession(parsed) ? parsed : null;
    } catch {
      localStorage.removeItem(AUTH_STORAGE_KEY);
      return null;
    }
  }

  private hasValidSession(session: AuthSession | null): boolean {
    if (!session?.token || !session.expiresAtUtc) {
      return false;
    }

    const expiresAt = Date.parse(session.expiresAtUtc);
    return Number.isFinite(expiresAt) && expiresAt > Date.now();
  }
}
