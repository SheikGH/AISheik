import { Component, Input } from '@angular/core';
import { cn } from '../../utils/cn';

export type UiButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';
export type UiButtonSize = 'sm' | 'md' | 'lg';

@Component({
  selector: 'app-ui-button',
  standalone: true,
  templateUrl: './ui-button.html',
})
export class UiButton {
  @Input() variant: UiButtonVariant = 'primary';
  @Input() size: UiButtonSize = 'md';
  @Input() type: 'button' | 'submit' | 'reset' = 'button';
  @Input() disabled = false;
  @Input() fullWidth = false;

  protected classes(): string {
    return cn(
      'inline-flex items-center justify-center gap-2 rounded-md font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600/40 disabled:pointer-events-none disabled:opacity-50',
      this.size === 'sm' && 'h-8 px-3 text-sm',
      this.size === 'md' && 'h-10 px-4 text-sm',
      this.size === 'lg' && 'h-11 px-5 text-base',
      this.variant === 'primary' && 'bg-teal-700 text-white hover:bg-teal-800',
      this.variant === 'secondary' && 'border border-slate-300 bg-white text-slate-800 hover:bg-slate-50',
      this.variant === 'ghost' && 'bg-transparent text-slate-700 hover:bg-slate-100',
      this.variant === 'danger' && 'bg-red-700 text-white hover:bg-red-800',
      this.fullWidth && 'w-full',
    );
  }
}
