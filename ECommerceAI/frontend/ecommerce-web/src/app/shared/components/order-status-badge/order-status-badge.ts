import { Component, Input } from '@angular/core';
import { OrderStatus } from '../../../core/models';
import { cn } from '../../utils/cn';

@Component({
  selector: 'app-order-status-badge',
  standalone: true,
  template: `<span [class]="classes()">{{ status }}</span>`,
})
export class OrderStatusBadge {
  @Input({ required: true }) status!: OrderStatus;

  protected classes(): string {
    return cn(
      'inline-flex rounded-full px-2.5 py-1 text-xs font-medium',
      this.status === 'Pending' && 'bg-amber-50 text-amber-800',
      this.status === 'Processing' && 'bg-sky-50 text-sky-800',
      this.status === 'Shipped' && 'bg-slate-100 text-slate-800',
      this.status === 'Delivered' && 'bg-teal-50 text-teal-800',
      this.status === 'Cancelled' && 'bg-red-50 text-red-800',
    );
  }
}
