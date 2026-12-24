import { Component, DestroyRef, inject, input, signal } from '@angular/core';
import { takeUntilDestroyed, toObservable } from '@angular/core/rxjs-interop';
import { ActivatedRoute, Router } from '@angular/router';
import {
  catchError,
  combineLatest,
  forkJoin,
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

@Component({
  selector: 'app-category-products-page',
  standalone: true,
  imports: [ProductGrid, UiEmptyState, UiPagination, UiSpinner],
  templateUrl: './category-products.page.html',
})
export class CategoryProductsPage {
  private readonly categoriesApi = inject(CategoryService);
  private readonly productsApi = inject(ProductService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  readonly id = input.required<string>();

  protected readonly loading = signal(true);
  protected readonly error = signal<string | null>(null);
  protected readonly category = signal<Category | null>(null);
  protected readonly result = signal<PagedResult<Product> | null>(null);

  constructor() {
    combineLatest([
      toObservable(this.id),
      this.route.queryParamMap.pipe(
        map((params) => Number(params.get('page') || PAGINATION.defaultPage)),
      ),
    ])
      .pipe(
        tap(() => {
          this.loading.set(true);
          this.error.set(null);
        }),
        switchMap(([rawId, page]) => {
          const categoryId = Number(rawId);
          if (!Number.isFinite(categoryId) || categoryId <= 0) {
            this.error.set('Invalid category id.');
            return of({ category: null, products: null });
          }

          return forkJoin({
            category: this.categoriesApi.getById(categoryId).pipe(
              catchError(() => {
                this.error.set('Category was not found.');
                return of(null);
              }),
            ),
            products: this.productsApi
              .getProducts({
                page,
                pageSize: PAGINATION.defaultPageSize,
                categoryId,
                isActive: true,
              })
              .pipe(
                catchError(() => {
                  this.error.set('Unable to load category products.');
                  return of(null);
                }),
              ),
          });
        }),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe(({ category, products }) => {
        this.category.set(category);
        this.result.set(products);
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
