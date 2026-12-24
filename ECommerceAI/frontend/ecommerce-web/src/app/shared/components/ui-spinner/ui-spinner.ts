import { Component, Input } from '@angular/core';
import { LoaderCircle, LucideAngularModule } from 'lucide-angular';
import { cn } from '../../utils/cn';

@Component({
  selector: 'app-ui-spinner',
  standalone: true,
  imports: [LucideAngularModule],
  templateUrl: './ui-spinner.html',
})
export class UiSpinner {
  @Input() label = 'Loading';
  @Input() size: 'sm' | 'md' | 'lg' = 'md';

  protected readonly LoaderCircle = LoaderCircle;

  protected sizePx(): number {
    return this.size === 'sm' ? 18 : this.size === 'lg' ? 32 : 24;
  }

  protected wrapClass(): string {
    return cn('inline-flex items-center gap-2 text-slate-600', this.size === 'lg' && 'text-base');
  }
}
