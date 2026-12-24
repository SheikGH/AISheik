import { Routes } from '@angular/router';
import { ProductDetailPage } from './product-detail.page';
import { ProductListPage } from './product-list.page';

export const PRODUCTS_ROUTES: Routes = [
  {
    path: '',
    component: ProductListPage,
  },
  {
    path: ':id',
    component: ProductDetailPage,
  },
];
