import { Injectable, signal } from '@angular/core';

export type NotificationTone = 'success' | 'error' | 'info';

export interface AppNotification {
  id: number;
  tone: NotificationTone;
  message: string;
}

@Injectable({ providedIn: 'root' })
export class NotificationService {
  private nextId = 1;
  private readonly notificationsSignal = signal<AppNotification[]>([]);

  readonly notifications = this.notificationsSignal.asReadonly();

  success(message: string): void {
    this.push('success', message);
  }

  error(message: string): void {
    this.push('error', message);
  }

  info(message: string): void {
    this.push('info', message);
  }

  dismiss(id: number): void {
    this.notificationsSignal.update((items) => items.filter((item) => item.id !== id));
  }

  clear(): void {
    this.notificationsSignal.set([]);
  }

  private push(tone: NotificationTone, message: string): void {
    const notification: AppNotification = {
      id: this.nextId++,
      tone,
      message,
    };

    this.notificationsSignal.update((items) => [...items, notification]);

    window.setTimeout(() => this.dismiss(notification.id), 5000);
  }
}
