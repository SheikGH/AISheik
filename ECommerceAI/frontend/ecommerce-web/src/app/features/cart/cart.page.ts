import { CurrencyPipe } from '@angular/common';
import { Component, DestroyRef, inject, OnInit, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { LucideAngularModule, Minus, Plus, Trash2 } from 'lucide-angular';
import { finalize } from 'rxjs';
import { CartItem } from '../../core/models';
import { CartService } from '../../core/services/cart.service';
import { NotificationService } from '../../core/services/notification.service';
import { UiButton } from '../../shared/components/ui-button/ui-button';
import { UiConfirmDialog } from '../../shared/components/ui-confirm-dialog/ui-confirm-dialog';
import { UiEmptyState } from '../../shared/components/ui-empty-state/ui-empty-state';
import { UiSpinner } from '../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-cart-page',
  standalone: true,
  imports: [
    CurrencyPipe,
    RouterLink,
    LucideAngularModule,
    UiButton,
    UiConfirmDialog,
    UiEmptyState,
    UiSpinner,
  ],
  templateUrl: './cart.page.html',
})
export class CartPage implements OnInit {
  private readonly cartApi = inject(CartService);
  private readonly notifications = inject(NotificationService);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly cart = this.cartApi.cart;
  protected readonly icons = { Minus, Plus, Trash2 };

  protected readonly loading = signal(true);
  protected readonly busyProductId = signal<number | null>(null);
  protected readonly clearing = signal(false);
  protected readonly confirmClearOpen = signal(false);

  ngOnInit(): void {
    this.cartApi
      .getCart()
      .pipe(
        finalize(() => this.loading.set(false)),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe();
  }

  protected decrease(item: CartItem): void {
    if (item.quantity <= 1) {
      this.remove(item);
      return;
    }

    this.setQuantity(item, item.quantity - 1);
  }

  protected increase(item: CartItem): void {
    if (item.quantity >= item.stockQuantity) {
      this.notifications.info('Quantity cannot exceed available stock.');
      return;
    }

    this.setQuantity(item, item.quantity + 1);
  }

  protected remove(item: CartItem): void {
    this.busyProductId.set(item.productId);
    this.cartApi
      .removeItem(item.productId)
      .pipe(finalize(() => this.busyProductId.set(null)))
      .subscribe({
        next: () => this.notifications.success(`${item.productName} removed from cart.`),
        error: () => undefined,
      });
  }

  protected askClear(): void {
    this.confirmClearOpen.set(true);
  }

  protected cancelClear(): void {
    this.confirmClearOpen.set(false);
  }

  protected confirmClear(): void {
    this.confirmClearOpen.set(false);
    this.clearing.set(true);
    this.cartApi
      .clear()
      .pipe(finalize(() => this.clearing.set(false)))
      .subscribe({
        next: () => this.notifications.success('Cart cleared.'),
        error: () => undefined,
      });
  }

  private setQuantity(item: CartItem, quantity: number): void {
    this.busyProductId.set(item.productId);
    this.cartApi
      .updateItem(item.productId, { quantity })
      .pipe(finalize(() => this.busyProductId.set(null)))
      .subscribe({ error: () => undefined });
  }
}
