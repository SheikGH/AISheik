import { Component, Input } from '@angular/core';
import { RouterLink } from '@angular/router';
import { Inbox, LucideAngularModule } from 'lucide-angular';
import { UiButton } from '../ui-button/ui-button';

@Component({
  selector: 'app-ui-empty-state',
  standalone: true,
  imports: [LucideAngularModule, UiButton, RouterLink],
  templateUrl: './ui-empty-state.html',
})
export class UiEmptyState {
  @Input({ required: true }) title!: string;
  @Input() description = '';
  @Input() actionLabel = '';
  @Input() actionLink: string | null = null;

  protected readonly Inbox = Inbox;
}
