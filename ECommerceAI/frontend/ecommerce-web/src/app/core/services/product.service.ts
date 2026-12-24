import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { environment } from '../../../environments/environment';
import {
  CreateProductRequest,
  PagedResult,
  Product,
  ProductQuery,
  UpdateProductRequest,
} from '../models';
import { toHttpParams } from '../../shared/utils/http-params';

@Injectable({ providedIn: 'root' })
export class ProductService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = `${environment.apiBaseUrl}/products`;

  getProducts(query: ProductQuery = {}): Observable<PagedResult<Product>> {
    return this.http.get<PagedResult<Product>>(this.baseUrl, {
      params: toHttpParams({
        page: query.page,
        pageSize: query.pageSize,
        search: query.search,
        categoryId: query.categoryId,
        isActive: query.isActive,
      }),
    });
  }

  searchProducts(query: ProductQuery & { search: string }): Observable<PagedResult<Product>> {
    return this.http.get<PagedResult<Product>>(`${this.baseUrl}/search`, {
      params: toHttpParams({
        search: query.search,
        page: query.page,
        pageSize: query.pageSize,
        categoryId: query.categoryId,
        isActive: query.isActive,
      }),
    });
  }

  getById(id: number): Observable<Product> {
    return this.http.get<Product>(`${this.baseUrl}/${id}`);
  }

  create(request: CreateProductRequest): Observable<Product> {
    return this.http.post<Product>(this.baseUrl, request);
  }

  update(id: number, request: UpdateProductRequest): Observable<Product> {
    return this.http.put<Product>(`${this.baseUrl}/${id}`, request);
  }

  delete(id: number): Observable<void> {
    return this.http.delete<void>(`${this.baseUrl}/${id}`);
  }
}
