import { CurrencyPipe } from '@angular/common';
import { Component, DestroyRef, inject, OnInit, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Router, RouterLink } from '@angular/router';
import { finalize } from 'rxjs';
import { Order } from '../../core/models';
import { AuthService } from '../../core/services/auth.service';
import { CartService } from '../../core/services/cart.service';
import { NotificationService } from '../../core/services/notification.service';
import { OrderService } from '../../core/services/order.service';
import { UiButton } from '../../shared/components/ui-button/ui-button';
import { UiEmptyState } from '../../shared/components/ui-empty-state/ui-empty-state';
import { UiSpinner } from '../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-checkout-page',
  standalone: true,
  imports: [CurrencyPipe, RouterLink, UiButton, UiEmptyState, UiSpinner],
  templateUrl: './checkout.page.html',
})
export class CheckoutPage implements OnInit {
  private readonly cartApi = inject(CartService);
  private readonly ordersApi = inject(OrderService);
  private readonly auth = inject(AuthService);
  private readonly notifications = inject(NotificationService);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly cart = this.cartApi.cart;
  protected readonly session = this.auth.session;

  protected readonly loading = signal(true);
  protected readonly placing = signal(false);
  protected readonly placedOrder = signal<Order | null>(null);

  ngOnInit(): void {
    this.cartApi
      .getCart()
      .pipe(
        finalize(() => this.loading.set(false)),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe();
  }

  protected placeOrder(): void {
    if (!this.cart() || this.cart()!.items.length === 0) {
      return;
    }

    this.placing.set(true);
    this.ordersApi
      .createFromCart()
      .pipe(finalize(() => this.placing.set(false)))
      .subscribe({
        next: (order) => {
          this.cartApi.clearLocal();
          this.placedOrder.set(order);
          this.notifications.success(`Order #${order.id} placed successfully.`);
        },
        error: () => undefined,
      });
  }

  protected viewOrder(): void {
    const order = this.placedOrder();
    if (!order) {
      return;
    }

    void this.router.navigate(['/orders', order.id]);
  }
}
