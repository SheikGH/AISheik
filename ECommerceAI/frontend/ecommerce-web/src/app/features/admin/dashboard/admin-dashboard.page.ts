import { CurrencyPipe, DatePipe } from '@angular/common';
import { Component, DestroyRef, inject, OnInit, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { RouterLink } from '@angular/router';
import { BookOpen, FolderTree, LucideAngularModule, Package, ShoppingBag } from 'lucide-angular';
import { catchError, finalize, forkJoin, of } from 'rxjs';
import { Category, Order, PagedResult, Product } from '../../../core/models';
import { CategoryService } from '../../../core/services/category.service';
import { OrderService } from '../../../core/services/order.service';
import { ProductService } from '../../../core/services/product.service';
import { OrderStatusBadge } from '../../../shared/components/order-status-badge/order-status-badge';
import { UiButton } from '../../../shared/components/ui-button/ui-button';
import { UiSpinner } from '../../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-admin-dashboard-page',
  standalone: true,
  imports: [
    CurrencyPipe,
    DatePipe,
    RouterLink,
    LucideAngularModule,
    OrderStatusBadge,
    UiButton,
    UiSpinner,
  ],
  templateUrl: './admin-dashboard.page.html',
})
export class AdminDashboardPage implements OnInit {
  private readonly productsApi = inject(ProductService);
  private readonly categoriesApi = inject(CategoryService);
  private readonly ordersApi = inject(OrderService);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly icons = { Package, FolderTree, ShoppingBag, BookOpen };
  protected readonly loading = signal(true);
  protected readonly productCount = signal(0);
  protected readonly categoryCount = signal(0);
  protected readonly orderCount = signal(0);
  protected readonly recentOrders = signal<Order[]>([]);

  ngOnInit(): void {
    forkJoin({
      products: this.productsApi.getProducts({ page: 1, pageSize: 1 }).pipe(
        catchError(() =>
          of<PagedResult<Product>>({
            items: [],
            page: 1,
            pageSize: 1,
            totalCount: 0,
            totalPages: 0,
          }),
        ),
      ),
      categories: this.categoriesApi.getAll().pipe(catchError(() => of([] as Category[]))),
      orders: this.ordersApi.getAll({ page: 1, pageSize: 5 }).pipe(
        catchError(() =>
          of<PagedResult<Order>>({
            items: [],
            page: 1,
            pageSize: 5,
            totalCount: 0,
            totalPages: 0,
          }),
        ),
      ),
    })
      .pipe(
        finalize(() => this.loading.set(false)),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe(({ products, categories, orders }) => {
        this.productCount.set(products.totalCount ?? 0);
        this.categoryCount.set(categories.length);
        this.orderCount.set(orders.totalCount ?? 0);
        this.recentOrders.set(orders.items ?? []);
      });
  }
}
