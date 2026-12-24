import { Component, DestroyRef, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed, toSignal } from '@angular/core/rxjs-interop';
import { FormControl, FormsModule, ReactiveFormsModule } from '@angular/forms';
import { ActivatedRoute, Router } from '@angular/router';
import { LucideAngularModule, Search } from 'lucide-angular';
import {
  catchError,
  debounceTime,
  distinctUntilChanged,
  map,
  of,
  switchMap,
  tap,
} from 'rxjs';
import { PAGINATION } from '../../core/config/app.constants';
import { Category, PagedResult, Product } from '../../core/models';
import { CategoryService } from '../../core/services/category.service';
import { ProductService } from '../../core/services/product.service';
import { ProductGrid } from '../../shared/components/product-grid/product-grid';
import { UiEmptyState } from '../../shared/components/ui-empty-state/ui-empty-state';
import { UiPagination } from '../../shared/components/ui-pagination/ui-pagination';
import { UiSpinner } from '../../shared/components/ui-spinner/ui-spinner';

type ClientSort = 'name' | 'priceAsc' | 'priceDesc';

@Component({
  selector: 'app-product-list-page',
  standalone: true,
  imports: [
    FormsModule,
    ReactiveFormsModule,
    LucideAngularModule,
    ProductGrid,
    UiEmptyState,
    UiPagination,
    UiSpinner,
  ],
  templateUrl: './product-list.page.html',
})
export class ProductListPage {
  private readonly productsApi = inject(ProductService);
  private readonly categoriesApi = inject(CategoryService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly Search = Search;
  protected readonly searchControl = new FormControl('', { nonNullable: true });
  protected readonly categoryControl = new FormControl<number | null>(null);
  protected readonly sortControl = new FormControl<ClientSort>('name', { nonNullable: true });

  protected readonly loading = signal(true);
  protected readonly error = signal<string | null>(null);
  protected readonly categories = signal<Category[]>([]);
  protected readonly result = signal<PagedResult<Product> | null>(null);

  protected readonly query = toSignal(
    this.route.queryParamMap.pipe(
      map((params) => ({
        page: Number(params.get('page') || PAGINATION.defaultPage),
        search: params.get('search') ?? '',
        categoryId: params.get('categoryId') ? Number(params.get('categoryId')) : null,
        sort: (params.get('sort') as ClientSort) || 'name',
      })),
    ),
    {
      initialValue: {
        page: PAGINATION.defaultPage,
        search: '',
        categoryId: null as number | null,
        sort: 'name' as ClientSort,
      },
    },
  );

  protected readonly sortedProducts = computed(() => {
    const items = [...(this.result()?.items ?? [])];
    switch (this.query().sort) {
      case 'priceAsc':
        return items.sort((a, b) => a.price - b.price);
      case 'priceDesc':
        return items.sort((a, b) => b.price - a.price);
      default:
        return items;
    }
  });

  constructor() {
    this.categoriesApi
      .getAll(true)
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
      this.sortControl.setValue((params.get('sort') as ClientSort) || 'name', { emitEvent: false });
    });

    this.searchControl.valueChanges
      .pipe(debounceTime(350), distinctUntilChanged(), takeUntilDestroyed(this.destroyRef))
      .subscribe((search) => this.updateQuery({ search, page: 1 }));

    this.categoryControl.valueChanges
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((categoryId) => this.updateQuery({ categoryId, page: 1 }));

    this.sortControl.valueChanges
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((sort) => this.updateQuery({ sort }));

    this.route.queryParamMap
      .pipe(
        map((params) => ({
          page: Number(params.get('page') || PAGINATION.defaultPage),
          search: params.get('search')?.trim() || '',
          categoryId: params.get('categoryId') ? Number(params.get('categoryId')) : null,
        })),
        distinctUntilChanged(
          (a, b) => a.page === b.page && a.search === b.search && a.categoryId === b.categoryId,
        ),
        tap(() => {
          this.loading.set(true);
          this.error.set(null);
        }),
        switchMap((params) =>
          this.productsApi
            .getProducts({
              page: params.page,
              pageSize: PAGINATION.defaultPageSize,
              search: params.search || null,
              categoryId: params.categoryId,
              isActive: true,
            })
            .pipe(
              catchError(() => {
                this.error.set('Unable to load products.');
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
    this.updateQuery({ page });
  }

  protected clearFilters(): void {
    void this.router.navigate([], {
      relativeTo: this.route,
      queryParams: {},
    });
  }

  private updateQuery(patch: {
    page?: number;
    search?: string;
    categoryId?: number | null;
    sort?: ClientSort;
  }): void {
    const current = this.query();
    const nextSearch = patch.search ?? current.search;
    const nextCategoryId = patch.categoryId === undefined ? current.categoryId : patch.categoryId;
    const nextSort = patch.sort ?? current.sort;

    void this.router.navigate([], {
      relativeTo: this.route,
      queryParams: {
        page: patch.page ?? current.page,
        search: nextSearch || null,
        categoryId: nextCategoryId,
        sort: nextSort === 'name' ? null : nextSort,
      },
      queryParamsHandling: 'merge',
    });
  }
}
