import { OrderStatus } from '../../core/models';

/** Allowed next statuses based on backend Order.ChangeStatus rules. */
export function nextOrderStatuses(current: OrderStatus): OrderStatus[] {
  switch (current) {
    case 'Pending':
      return ['Processing', 'Cancelled'];
    case 'Processing':
      return ['Shipped', 'Cancelled'];
    case 'Shipped':
      return ['Delivered'];
    default:
      return [];
  }
}
