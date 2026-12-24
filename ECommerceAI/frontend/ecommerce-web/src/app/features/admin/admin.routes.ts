import { Routes } from '@angular/router';
import { AdminCategoriesPage } from './categories/admin-categories.page';
import { AdminDashboardPage } from './dashboard/admin-dashboard.page';
import { AdminKnowledgePage } from './knowledge/admin-knowledge.page';
import { AdminOrderDetailPage } from './orders/admin-order-detail.page';
import { AdminOrdersPage } from './orders/admin-orders.page';
import { AdminProductFormPage } from './products/admin-product-form.page';
import { AdminProductsPage } from './products/admin-products.page';

export const ADMIN_ROUTES: Routes = [
  {
    path: '',
    component: AdminDashboardPage,
  },
  {
    path: 'products',
    component: AdminProductsPage,
  },
  {
    path: 'products/new',
    component: AdminProductFormPage,
  },
  {
    path: 'products/:id/edit',
    component: AdminProductFormPage,
  },
  {
    path: 'categories',
    component: AdminCategoriesPage,
  },
  {
    path: 'knowledge',
    component: AdminKnowledgePage,
  },
  {
    path: 'orders',
    component: AdminOrdersPage,
  },
  {
    path: 'orders/:id',
    component: AdminOrderDetailPage,
  },
];
