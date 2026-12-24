import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { environment } from '../../../environments/environment';
import { Order, OrderQuery, PagedResult, UpdateOrderStatusRequest } from '../models';
import { toHttpParams } from '../../shared/utils/http-params';

@Injectable({ providedIn: 'root' })
export class OrderService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = `${environment.apiBaseUrl}/orders`;

  getAll(query: OrderQuery = {}): Observable<PagedResult<Order>> {
    return this.http.get<PagedResult<Order>>(this.baseUrl, {
      params: toHttpParams({
        page: query.page,
        pageSize: query.pageSize,
        status: query.status,
      }),
    });
  }

  getMyOrders(query: Omit<OrderQuery, 'status'> = {}): Observable<PagedResult<Order>> {
    return this.http.get<PagedResult<Order>>(`${this.baseUrl}/customer`, {
      params: toHttpParams({
        page: query.page,
        pageSize: query.pageSize,
      }),
    });
  }

  getById(id: number): Observable<Order> {
    return this.http.get<Order>(`${this.baseUrl}/${id}`);
  }

  createFromCart(): Observable<Order> {
    return this.http.post<Order>(this.baseUrl, {});
  }

  updateStatus(id: number, request: UpdateOrderStatusRequest): Observable<Order> {
    return this.http.put<Order>(`${this.baseUrl}/${id}/status`, request);
  }
}
