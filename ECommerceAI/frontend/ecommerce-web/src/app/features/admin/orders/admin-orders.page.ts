import { CurrencyPipe, DatePipe } from '@angular/common';
import { Component, DestroyRef, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormControl, ReactiveFormsModule } from '@angular/forms';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';
import {
  catchError,
  distinctUntilChanged,
  map,
  of,
  switchMap,
  tap,
} from 'rxjs';
import { PAGINATION } from '../../../core/config/app.constants';
import { Order, OrderStatus, PagedResult } from '../../../core/models';
import { OrderService } from '../../../core/services/order.service';
import { OrderStatusBadge } from '../../../shared/components/order-status-badge/order-status-badge';
import { UiEmptyState } from '../../../shared/components/ui-empty-state/ui-empty-state';
import { UiPagination } from '../../../shared/components/ui-pagination/ui-pagination';
import { UiSpinner } from '../../../shared/components/ui-spinner/ui-spinner';

const STATUS_OPTIONS: Array<OrderStatus | 'all'> = [
  'all',
  'Pending',
  'Processing',
  'Shipped',
  'Delivered',
  'Cancelled',
];

@Component({
  selector: 'app-admin-orders-page',
  standalone: true,
  imports: [
    CurrencyPipe,
    DatePipe,
    ReactiveFormsModule,
    RouterLink,
    OrderStatusBadge,
    UiEmptyState,
    UiPagination,
    UiSpinner,
  ],
  templateUrl: './admin-orders.page.html',
})
export class AdminOrdersPage {
  private readonly ordersApi = inject(OrderService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly statusOptions = STATUS_OPTIONS;
  protected readonly statusControl = new FormControl<OrderStatus | 'all'>('all', {
    nonNullable: true,
  });

  protected readonly loading = signal(true);
  protected readonly result = signal<PagedResult<Order> | null>(null);

  constructor() {
    this.route.queryParamMap.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((params) => {
      const status = (params.get('status') as OrderStatus | null) ?? 'all';
      this.statusControl.setValue(status === null ? 'all' : status, { emitEvent: false });
    });

    this.statusControl.valueChanges
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((status) => {
        void this.router.navigate([], {
          relativeTo: this.route,
          queryParams: {
            page: 1,
            status: status === 'all' ? null : status,
          },
          queryParamsHandling: 'merge',
        });
      });

    this.route.queryParamMap
      .pipe(
        map((params) => ({
          page: Number(params.get('page') || PAGINATION.defaultPage),
          status: (params.get('status') as OrderStatus | null) ?? null,
        })),
        distinctUntilChanged((a, b) => a.page === b.page && a.status === b.status),
        tap(() => this.loading.set(true)),
        switchMap((query) =>
          this.ordersApi
            .getAll({
              page: query.page,
              pageSize: PAGINATION.defaultPageSize,
              status: query.status,
            })
            .pipe(catchError(() => of(null))),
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
