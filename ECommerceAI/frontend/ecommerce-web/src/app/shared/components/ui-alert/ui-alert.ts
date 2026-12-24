import { Component, EventEmitter, Input, Output } from '@angular/core';
import { CircleAlert, CircleCheck, Info, LucideAngularModule, X } from 'lucide-angular';
import { NotificationTone } from '../../../core/services/notification.service';
import { cn } from '../../utils/cn';

@Component({
  selector: 'app-ui-alert',
  standalone: true,
  imports: [LucideAngularModule],
  templateUrl: './ui-alert.html',
})
export class UiAlert {
  @Input({ required: true }) tone!: NotificationTone;
  @Input({ required: true }) message!: string;
  @Input() dismissible = true;

  @Output() readonly dismissed = new EventEmitter<void>();

  protected readonly icons = {
    CircleAlert,
    CircleCheck,
    Info,
    X,
  };

  protected containerClass(): string {
    return cn(
      'flex items-start gap-3 rounded-md border px-4 py-3 text-sm',
      this.tone === 'success' && 'border-teal-200 bg-teal-50 text-teal-900',
      this.tone === 'error' && 'border-red-200 bg-red-50 text-red-900',
      this.tone === 'info' && 'border-slate-200 bg-slate-50 text-slate-800',
    );
  }

  protected icon(): typeof CircleAlert {
    switch (this.tone) {
      case 'success':
        return CircleCheck;
      case 'error':
        return CircleAlert;
      default:
        return Info;
    }
  }
}
