import { Routes } from '@angular/router';
import { OrderDetailPage } from './order-detail.page';
import { OrderListPage } from './order-list.page';

export const ORDERS_ROUTES: Routes = [
  {
    path: '',
    component: OrderListPage,
  },
  {
    path: ':id',
    component: OrderDetailPage,
  },
];
