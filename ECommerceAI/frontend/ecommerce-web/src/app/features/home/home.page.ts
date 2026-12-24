import { CurrencyPipe } from '@angular/common';
import { Component, DestroyRef, inject, OnInit, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { ArrowRight, LucideAngularModule } from 'lucide-angular';
import { forkJoin } from 'rxjs';
import { APP_NAME } from '../../core/config/app.constants';
import { Category, Product } from '../../core/models';
import { CategoryService } from '../../core/services/category.service';
import { ProductService } from '../../core/services/product.service';
import { ProductGrid } from '../../shared/components/product-grid/product-grid';
import { UiButton } from '../../shared/components/ui-button/ui-button';
import { UiEmptyState } from '../../shared/components/ui-empty-state/ui-empty-state';
import { UiSpinner } from '../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-home-page',
  standalone: true,
  imports: [
    RouterLink,
    CurrencyPipe,
    LucideAngularModule,
    ProductGrid,
    UiButton,
    UiEmptyState,
    UiSpinner,
  ],
  templateUrl: './home.page.html',
})
export class HomePage implements OnInit {
  private readonly productsApi = inject(ProductService);
  private readonly categoriesApi = inject(CategoryService);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly appName = APP_NAME;
  protected readonly ArrowRight = ArrowRight;

  protected readonly loading = signal(true);
  protected readonly error = signal<string | null>(null);
  protected readonly categories = signal<Category[]>([]);
  protected readonly featuredProducts = signal<Product[]>([]);
  protected readonly shopProducts = signal<Product[]>([]);

  ngOnInit(): void {
    forkJoin({
      categories: this.categoriesApi.getAll(true),
      products: this.productsApi.getProducts({ page: 1, pageSize: 8, isActive: true }),
    })
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: ({ categories, products }) => {
          this.categories.set(categories);
          this.featuredProducts.set(products.items);
          this.shopProducts.set(products.items);
          this.loading.set(false);
        },
        error: () => {
          this.error.set('Unable to load the storefront right now.');
          this.loading.set(false);
        },
      });
  }
}
