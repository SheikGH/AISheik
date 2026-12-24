import { Component, DestroyRef, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed, toObservable } from '@angular/core/rxjs-interop';
import { Router, RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import {
  LogOut,
  LucideAngularModule,
  Menu,
  Package,
  ShoppingCart,
  UserRound,
  X,
} from 'lucide-angular';
import { catchError, EMPTY, switchMap } from 'rxjs';
import { APP_NAME } from '../../core/config/app.constants';
import { AuthService } from '../../core/services/auth.service';
import { CartService } from '../../core/services/cart.service';
import { ChatbotWidgetComponent } from '../../features/ai-chatbot/components/chatbot-widget/chatbot-widget';
import { ToastHost } from '../../shared/components/toast-host/toast-host';
import { UiButton } from '../../shared/components/ui-button/ui-button';

@Component({
  selector: 'app-customer-layout',
  standalone: true,
  imports: [
    RouterOutlet,
    RouterLink,
    RouterLinkActive,
    LucideAngularModule,
    ToastHost,
    UiButton,
    ChatbotWidgetComponent,
  ],
  templateUrl: './customer-layout.html',
})
export class CustomerLayout {
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);
  private readonly cartApi = inject(CartService);

  protected readonly appName = APP_NAME;
  protected readonly auth = inject(AuthService);
  protected readonly itemCount = this.cartApi.itemCount;
  protected readonly mobileOpen = signal(false);
  protected readonly showCustomerShopping = computed(
    () => !this.auth.isAuthenticated() || this.auth.isUser(),
  );

  protected readonly icons = {
    Menu,
    X,
    ShoppingCart,
    Package,
    UserRound,
    LogOut,
  };

  protected readonly navLinks = computed(() => {
    const links = [
      { label: 'Home', path: '/' },
      { label: 'Products', path: '/products' },
    ];

    if (this.auth.isUser()) {
      links.push({ label: 'Orders', path: '/orders' });
    }

    return links;
  });

  constructor() {
    toObservable(this.auth.isAuthenticated)
      .pipe(
        switchMap((isAuthenticated) => {
          if (!isAuthenticated || !this.auth.isUser()) {
            this.cartApi.clearLocal();
            return EMPTY;
          }

          return this.cartApi.getCart().pipe(catchError(() => EMPTY));
        }),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe();
  }

  protected toggleMobile(): void {
    this.mobileOpen.update((open) => !open);
  }

  protected closeMobile(): void {
    this.mobileOpen.set(false);
  }

  protected logout(): void {
    this.auth.logout();
    this.cartApi.clearLocal();
    this.closeMobile();
    void this.router.navigate(['/']);
  }
}
