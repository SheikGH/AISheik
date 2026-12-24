import { Routes } from '@angular/router';
import { CategoryProductsPage } from './category-products.page';

export const CATEGORIES_ROUTES: Routes = [
  {
    path: ':id',
    component: CategoryProductsPage,
  },
];
