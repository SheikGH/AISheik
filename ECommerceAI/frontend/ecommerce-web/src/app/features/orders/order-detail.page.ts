import { CurrencyPipe, DatePipe } from '@angular/common';
import { Component, DestroyRef, inject, input, signal } from '@angular/core';
import { takeUntilDestroyed, toObservable } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, of, switchMap, tap } from 'rxjs';
import { Order } from '../../core/models';
import { OrderService } from '../../core/services/order.service';
import { OrderStatusBadge } from '../../shared/components/order-status-badge/order-status-badge';
import { UiEmptyState } from '../../shared/components/ui-empty-state/ui-empty-state';
import { UiSpinner } from '../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-order-detail-page',
  standalone: true,
  imports: [CurrencyPipe, DatePipe, RouterLink, OrderStatusBadge, UiEmptyState, UiSpinner],
  templateUrl: './order-detail.page.html',
})
export class OrderDetailPage {
  private readonly ordersApi = inject(OrderService);
  private readonly destroyRef = inject(DestroyRef);

  readonly id = input.required<string>();

  protected readonly loading = signal(true);
  protected readonly error = signal<string | null>(null);
  protected readonly order = signal<Order | null>(null);

  constructor() {
    toObservable(this.id)
      .pipe(
        tap(() => {
          this.loading.set(true);
          this.error.set(null);
        }),
        switchMap((rawId) => {
          const orderId = Number(rawId);
          if (!Number.isFinite(orderId) || orderId <= 0) {
            this.error.set('Invalid order id.');
            return of(null);
          }

          return this.ordersApi.getById(orderId).pipe(
            catchError(() => {
              this.error.set('Order was not found or could not be loaded.');
              return of(null);
            }),
          );
        }),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe((order) => {
        this.order.set(order);
        this.loading.set(false);
      });
  }
}
