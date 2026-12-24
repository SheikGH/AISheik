export type OrderStatus =
  | 'Pending'
  | 'Processing'
  | 'Shipped'
  | 'Delivered'
  | 'Cancelled';

export interface Order {
  id: number;
  customerId: string;
  orderDate: string;
  status: OrderStatus;
  subtotal: number;
  total: number;
  items: OrderItem[];
}

export interface OrderItem {
  id: number;
  productId: number;
  productName: string;
  unitPrice: number;
  quantity: number;
  lineTotal: number;
}

export interface OrderQuery {
  page?: number;
  pageSize?: number;
  status?: OrderStatus | null;
}

export interface UpdateOrderStatusRequest {
  status: OrderStatus;
}
