import { CurrencyPipe, DatePipe } from '@angular/common';
import { Component, DestroyRef, inject, input, signal } from '@angular/core';
import { takeUntilDestroyed, toObservable } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { catchError, finalize, of, switchMap, tap } from 'rxjs';
import { Order, OrderStatus } from '../../../core/models';
import { NotificationService } from '../../../core/services/notification.service';
import { OrderService } from '../../../core/services/order.service';
import { OrderStatusBadge } from '../../../shared/components/order-status-badge/order-status-badge';
import { UiButton } from '../../../shared/components/ui-button/ui-button';
import { UiEmptyState } from '../../../shared/components/ui-empty-state/ui-empty-state';
import { UiSpinner } from '../../../shared/components/ui-spinner/ui-spinner';
import { nextOrderStatuses } from '../../../shared/utils/order-status';

@Component({
  selector: 'app-admin-order-detail-page',
  standalone: true,
  imports: [
    CurrencyPipe,
    DatePipe,
    RouterLink,
    OrderStatusBadge,
    UiButton,
    UiEmptyState,
    UiSpinner,
  ],
  templateUrl: './admin-order-detail.page.html',
})
export class AdminOrderDetailPage {
  private readonly ordersApi = inject(OrderService);
  private readonly notifications = inject(NotificationService);
  private readonly destroyRef = inject(DestroyRef);

  readonly id = input.required<string>();

  protected readonly loading = signal(true);
  protected readonly updating = signal(false);
  protected readonly error = signal<string | null>(null);
  protected readonly order = signal<Order | null>(null);
  protected readonly nextStatuses = signal<OrderStatus[]>([]);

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
        this.nextStatuses.set(order ? nextOrderStatuses(order.status) : []);
        this.loading.set(false);
      });
  }

  protected updateStatus(status: OrderStatus): void {
    const current = this.order();
    if (!current) {
      return;
    }

    this.updating.set(true);
    this.ordersApi
      .updateStatus(current.id, { status })
      .pipe(finalize(() => this.updating.set(false)))
      .subscribe({
        next: (order) => {
          this.order.set(order);
          this.nextStatuses.set(nextOrderStatuses(order.status));
          this.notifications.success(`Order status updated to ${order.status}.`);
        },
        error: () => undefined,
      });
  }
}
