import { Component, inject } from '@angular/core';
import { NotificationService } from '../../../core/services/notification.service';
import { UiAlert } from '../ui-alert/ui-alert';

@Component({
  selector: 'app-toast-host',
  standalone: true,
  imports: [UiAlert],
  templateUrl: './toast-host.html',
})
export class ToastHost {
  protected readonly notifications = inject(NotificationService);
}
