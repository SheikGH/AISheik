import { CurrencyPipe, DatePipe } from '@angular/common';
import { Component, DestroyRef, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';
import {
  catchError,
  distinctUntilChanged,
  map,
  of,
  switchMap,
  tap,
} from 'rxjs';
import { PAGINATION } from '../../core/config/app.constants';
import { Order, PagedResult } from '../../core/models';
import { OrderService } from '../../core/services/order.service';
import { OrderStatusBadge } from '../../shared/components/order-status-badge/order-status-badge';
import { UiEmptyState } from '../../shared/components/ui-empty-state/ui-empty-state';
import { UiPagination } from '../../shared/components/ui-pagination/ui-pagination';
import { UiSpinner } from '../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-order-list-page',
  standalone: true,
  imports: [
    CurrencyPipe,
    DatePipe,
    RouterLink,
    OrderStatusBadge,
    UiEmptyState,
    UiPagination,
    UiSpinner,
  ],
  templateUrl: './order-list.page.html',
})
export class OrderListPage {
  private readonly ordersApi = inject(OrderService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly loading = signal(true);
  protected readonly error = signal<string | null>(null);
  protected readonly result = signal<PagedResult<Order> | null>(null);

  constructor() {
    this.route.queryParamMap
      .pipe(
        map((params) => Number(params.get('page') || PAGINATION.defaultPage)),
        distinctUntilChanged(),
        tap(() => {
          this.loading.set(true);
          this.error.set(null);
        }),
        switchMap((page) =>
          this.ordersApi.getMyOrders({ page, pageSize: PAGINATION.defaultPageSize }).pipe(
            catchError(() => {
              this.error.set('Unable to load your orders.');
              return of(null);
            }),
          ),
        ),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe((result) => {
        this.result.set(result);
        this.loading.set(false);
      });
  }

  protected onPageChange(page: number): void {
    void this.router.navigate([], {
      relativeTo: this.route,
      queryParams: { page },
      queryParamsHandling: 'merge',
    });
  }
}
