import { Component, inject, signal } from '@angular/core';
import { Router, RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import {
  BookOpen,
  FolderTree,
  LayoutDashboard,
  LogOut,
  LucideAngularModule,
  Menu,
  Package,
  ShoppingBag,
  X,
} from 'lucide-angular';
import { APP_NAME } from '../../core/config/app.constants';
import { AuthService } from '../../core/services/auth.service';
import { ToastHost } from '../../shared/components/toast-host/toast-host';
import { UiButton } from '../../shared/components/ui-button/ui-button';
import { cn } from '../../shared/utils/cn';

@Component({
  selector: 'app-admin-layout',
  standalone: true,
  imports: [
    RouterOutlet,
    RouterLink,
    RouterLinkActive,
    LucideAngularModule,
    ToastHost,
    UiButton,
  ],
  templateUrl: './admin-layout.html',
})
export class AdminLayout {
  private readonly router = inject(Router);

  protected readonly appName = APP_NAME;
  protected readonly auth = inject(AuthService);
  protected readonly sidebarOpen = signal(false);

  protected readonly icons = {
    Menu,
    X,
    LayoutDashboard,
    Package,
    FolderTree,
    BookOpen,
    ShoppingBag,
    LogOut,
  };

  protected readonly navLinks = [
    { label: 'Dashboard', path: '/admin', exact: true, icon: LayoutDashboard },
    { label: 'Products', path: '/admin/products', exact: false, icon: Package },
    { label: 'Categories', path: '/admin/categories', exact: false, icon: FolderTree },
    { label: 'FAQ knowledge', path: '/admin/knowledge', exact: false, icon: BookOpen },
    { label: 'Orders', path: '/admin/orders', exact: false, icon: ShoppingBag },
  ];

  protected sidebarClass(): string {
    return cn(
      'fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-slate-200 bg-slate-900 text-slate-100 transition-transform lg:static lg:translate-x-0',
      this.sidebarOpen() ? 'translate-x-0' : '-translate-x-full',
    );
  }

  protected toggleSidebar(): void {
    this.sidebarOpen.update((open) => !open);
  }

  protected closeSidebar(): void {
    this.sidebarOpen.set(false);
  }

  protected logout(): void {
    this.auth.logout();
    void this.router.navigate(['/login']);
  }
}
