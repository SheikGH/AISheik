import { CurrencyPipe } from '@angular/common';
import { Component, DestroyRef, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormControl, FormsModule, ReactiveFormsModule } from '@angular/forms';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';
import { LucideAngularModule, Pencil, Plus, Search, Trash2 } from 'lucide-angular';
import {
  catchError,
  debounceTime,
  distinctUntilChanged,
  finalize,
  map,
  of,
  switchMap,
  tap,
} from 'rxjs';
import { PAGINATION } from '../../../core/config/app.constants';
import { Category, PagedResult, Product } from '../../../core/models';
import { CategoryService } from '../../../core/services/category.service';
import { NotificationService } from '../../../core/services/notification.service';
import { ProductService } from '../../../core/services/product.service';
import { UiButton } from '../../../shared/components/ui-button/ui-button';
import { UiConfirmDialog } from '../../../shared/components/ui-confirm-dialog/ui-confirm-dialog';
import { UiEmptyState } from '../../../shared/components/ui-empty-state/ui-empty-state';
import { UiPagination } from '../../../shared/components/ui-pagination/ui-pagination';
import { UiSpinner } from '../../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-admin-products-page',
  standalone: true,
  imports: [
    CurrencyPipe,
    FormsModule,
    ReactiveFormsModule,
    RouterLink,
    LucideAngularModule,
    UiButton,
    UiConfirmDialog,
    UiEmptyState,
    UiPagination,
    UiSpinner,
  ],
  templateUrl: './admin-products.page.html',
})
export class AdminProductsPage {
  private readonly productsApi = inject(ProductService);
  private readonly categoriesApi = inject(CategoryService);
  private readonly notifications = inject(NotificationService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly icons = { Search, Plus, Pencil, Trash2 };
  protected readonly searchControl = new FormControl('', { nonNullable: true });
  protected readonly categoryControl = new FormControl<number | null>(null);
  protected readonly activeControl = new FormControl<string>('all', { nonNullable: true });

  protected readonly loading = signal(true);
  protected readonly categories = signal<Category[]>([]);
  protected readonly result = signal<PagedResult<Product> | null>(null);
  protected readonly deleteTarget = signal<Product | null>(null);
  protected readonly deleting = signal(false);

  constructor() {
    this.categoriesApi
      .getAll()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (categories) => this.categories.set(categories),
      });

    this.route.queryParamMap.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((params) => {
      this.searchControl.setValue(params.get('search') ?? '', { emitEvent: false });
      this.categoryControl.setValue(
        params.get('categoryId') ? Number(params.get('categoryId')) : null,
        { emitEvent: false },
      );
      this.activeControl.setValue(params.get('isActive') ?? 'all', { emitEvent: false });
    });

    this.searchControl.valueChanges
      .pipe(debounceTime(350), distinctUntilChanged(), takeUntilDestroyed(this.destroyRef))
      .subscribe((search) => this.patchQuery({ search, page: 1 }));

    this.categoryControl.valueChanges
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((categoryId) => this.patchQuery({ categoryId, page: 1 }));

    this.activeControl.valueChanges
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((isActive) => this.patchQuery({ isActive, page: 1 }));

    this.route.queryParamMap
      .pipe(
        map((params) => ({
          page: Number(params.get('page') || PAGINATION.defaultPage),
          search: params.get('search')?.trim() || '',
          categoryId: params.get('categoryId') ? Number(params.get('categoryId')) : null,
          isActive: params.get('isActive'),
        })),
        distinctUntilChanged(
          (a, b) =>
            a.page === b.page &&
            a.search === b.search &&
            a.categoryId === b.categoryId &&
            a.isActive === b.isActive,
        ),
        tap(() => this.loading.set(true)),
        switchMap((query) =>
          this.productsApi
            .getProducts({
              page: query.page,
              pageSize: PAGINATION.defaultPageSize,
              search: query.search || null,
              categoryId: query.categoryId,
              isActive:
                query.isActive === 'true' ? true : query.isActive === 'false' ? false : null,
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
    this.patchQuery({ page });
  }

  protected askDelete(product: Product): void {
    this.deleteTarget.set(product);
  }

  protected cancelDelete(): void {
    this.deleteTarget.set(null);
  }

  protected confirmDelete(): void {
    const product = this.deleteTarget();
    if (!product) {
      return;
    }

    this.deleting.set(true);
    this.productsApi
      .delete(product.id)
      .pipe(finalize(() => this.deleting.set(false)))
      .subscribe({
        next: () => {
          this.notifications.success(`Deleted ${product.name}.`);
          this.deleteTarget.set(null);
          this.reloadCurrent();
        },
        error: () => undefined,
      });
  }

  private reloadCurrent(): void {
    const page = Number(this.route.snapshot.queryParamMap.get('page') || 1);
    this.patchQuery({ page });
    // Force refresh even if page unchanged
    this.loading.set(true);
    this.productsApi
      .getProducts({
        page,
        pageSize: PAGINATION.defaultPageSize,
        search: this.searchControl.value || null,
        categoryId: this.categoryControl.value,
        isActive:
          this.activeControl.value === 'true'
            ? true
            : this.activeControl.value === 'false'
              ? false
              : null,
      })
      .pipe(
        catchError(() => of(null)),
        finalize(() => this.loading.set(false)),
      )
      .subscribe((result) => this.result.set(result));
  }

  private patchQuery(patch: {
    page?: number;
    search?: string;
    categoryId?: number | null;
    isActive?: string;
  }): void {
    const params = this.route.snapshot.queryParamMap;
    void this.router.navigate([], {
      relativeTo: this.route,
      queryParams: {
        page: patch.page ?? Number(params.get('page') || 1),
        search: (patch.search ?? params.get('search') ?? '') || null,
        categoryId:
          patch.categoryId === undefined
            ? params.get('categoryId')
            : patch.categoryId,
        isActive:
          patch.isActive === undefined
            ? params.get('isActive') === 'all'
              ? null
              : params.get('isActive')
            : patch.isActive === 'all'
              ? null
              : patch.isActive,
      },
      queryParamsHandling: 'merge',
    });
  }
}
