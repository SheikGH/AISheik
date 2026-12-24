import { Component, EventEmitter, Input, Output } from '@angular/core';
import { UiButton } from '../ui-button/ui-button';

@Component({
  selector: 'app-ui-confirm-dialog',
  standalone: true,
  imports: [UiButton],
  templateUrl: './ui-confirm-dialog.html',
})
export class UiConfirmDialog {
  @Input({ required: true }) open!: boolean;
  @Input({ required: true }) title!: string;
  @Input() message = '';
  @Input() confirmLabel = 'Confirm';
  @Input() cancelLabel = 'Cancel';
  @Input() danger = false;

  @Output() readonly confirmed = new EventEmitter<void>();
  @Output() readonly cancelled = new EventEmitter<void>();
}
