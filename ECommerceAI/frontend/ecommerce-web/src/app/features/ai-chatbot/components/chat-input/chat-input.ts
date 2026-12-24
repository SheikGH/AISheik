import { Component, input, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { LucideAngularModule, Send } from 'lucide-angular';

@Component({
  selector: 'app-chat-input',
  standalone: true,
  imports: [FormsModule, LucideAngularModule],
  templateUrl: './chat-input.html',
})
export class ChatInputComponent {
  readonly disabled = input(false);
  readonly send = output<string>();

  protected readonly draft = signal('');
  protected readonly icons = { Send };
  protected readonly maxLength = 8000;

  protected submit(): void {
    const value = this.draft().trim();
    if (!value || this.disabled()) {
      return;
    }

    this.send.emit(value);
    this.draft.set('');
  }

  protected onKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      this.submit();
    }
  }
}
