import { HttpClient } from '@angular/common/http';
import { Injectable, computed, inject, signal } from '@angular/core';
import { Observable, tap } from 'rxjs';
import { environment } from '../../../environments/environment';
import { AddCartItemRequest, Cart, UpdateCartItemRequest } from '../models';

@Injectable({ providedIn: 'root' })
export class CartService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = `${environment.apiBaseUrl}/cart`;
  private readonly cartSignal = signal<Cart | null>(null);

  readonly cart = this.cartSignal.asReadonly();
  readonly itemCount = computed(
    () => this.cartSignal()?.items.reduce((sum, item) => sum + item.quantity, 0) ?? 0,
  );
  readonly isEmpty = computed(() => (this.cartSignal()?.items.length ?? 0) === 0);

  getCart(): Observable<Cart> {
    return this.http.get<Cart>(this.baseUrl).pipe(tap((cart) => this.cartSignal.set(cart)));
  }

  addItem(request: AddCartItemRequest): Observable<Cart> {
    return this.http
      .post<Cart>(`${this.baseUrl}/items`, request)
      .pipe(tap((cart) => this.cartSignal.set(cart)));
  }

  updateItem(productId: number, request: UpdateCartItemRequest): Observable<Cart> {
    return this.http
      .put<Cart>(`${this.baseUrl}/items/${productId}`, request)
      .pipe(tap((cart) => this.cartSignal.set(cart)));
  }

  removeItem(productId: number): Observable<void> {
    return this.http.delete<void>(`${this.baseUrl}/items/${productId}`).pipe(
      tap(() => {
        const current = this.cartSignal();
        if (!current) {
          return;
        }

        const items = current.items.filter((item) => item.productId !== productId);
        const total = items.reduce((sum, item) => sum + item.lineTotal, 0);
        this.cartSignal.set({ ...current, items, total });
      }),
    );
  }

  clear(): Observable<void> {
    return this.http.delete<void>(this.baseUrl).pipe(tap(() => this.clearLocal()));
  }

  clearLocal(): void {
    this.cartSignal.set(null);
  }
}
