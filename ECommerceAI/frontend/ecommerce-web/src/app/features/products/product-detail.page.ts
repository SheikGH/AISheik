import { CurrencyPipe } from '@angular/common';
import { Component, DestroyRef, inject, input, signal } from '@angular/core';
import { takeUntilDestroyed, toObservable } from '@angular/core/rxjs-interop';
import { FormControl, ReactiveFormsModule, Validators } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { catchError, finalize, of, switchMap, tap } from 'rxjs';
import { Product } from '../../core/models';
import { AuthService } from '../../core/services/auth.service';
import { CartService } from '../../core/services/cart.service';
import { NotificationService } from '../../core/services/notification.service';
import { ProductService } from '../../core/services/product.service';
import { UiButton } from '../../shared/components/ui-button/ui-button';
import { UiEmptyState } from '../../shared/components/ui-empty-state/ui-empty-state';
import { UiSpinner } from '../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-product-detail-page',
  standalone: true,
  imports: [CurrencyPipe, ReactiveFormsModule, RouterLink, UiButton, UiEmptyState, UiSpinner],
  templateUrl: './product-detail.page.html',
})
export class ProductDetailPage {
  private readonly productsApi = inject(ProductService);
  private readonly cartApi = inject(CartService);
  private readonly auth = inject(AuthService);
  private readonly notifications = inject(NotificationService);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  readonly id = input.required<string>();

  protected readonly isAuthenticated = this.auth.isAuthenticated;
  protected readonly loading = signal(true);
  protected readonly error = signal<string | null>(null);
  protected readonly product = signal<Product | null>(null);
  protected readonly adding = signal(false);
  protected readonly quantityControl = new FormControl(1, {
    nonNullable: true,
    validators: [Validators.required, Validators.min(1)],
  });

  constructor() {
    toObservable(this.id)
      .pipe(
        tap(() => {
          this.loading.set(true);
          this.error.set(null);
          this.quantityControl.setValue(1);
        }),
        switchMap((rawId) => {
          const productId = Number(rawId);
          if (!Number.isFinite(productId) || productId <= 0) {
            this.error.set('Invalid product id.');
            return of(null);
          }

          return this.productsApi.getById(productId).pipe(
            catchError(() => {
              this.error.set('Product was not found or could not be loaded.');
              return of(null);
            }),
          );
        }),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe((product) => {
        this.product.set(product);
        this.loading.set(false);
      });
  }

  protected addToCart(): void {
    const product = this.product();
    if (!product) {
      return;
    }

    if (!this.auth.isAuthenticated()) {
      void this.router.navigate(['/login'], {
        queryParams: { returnUrl: `/products/${product.id}` },
      });
      return;
    }

    const quantity = this.quantityControl.value;
    if (quantity < 1 || quantity > product.stockQuantity) {
      this.notifications.error('Choose a valid quantity within available stock.');
      return;
    }

    this.adding.set(true);
    this.cartApi
      .addItem({ productId: product.id, quantity })
      .pipe(finalize(() => this.adding.set(false)))
      .subscribe({
        next: () => this.notifications.success(`${product.name} added to cart.`),
        error: () => undefined,
      });
  }
}
