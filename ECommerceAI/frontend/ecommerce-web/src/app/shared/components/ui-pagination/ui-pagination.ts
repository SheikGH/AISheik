import { Component, EventEmitter, Input, Output } from '@angular/core';
import { ChevronLeft, ChevronRight, LucideAngularModule } from 'lucide-angular';
import { UiButton } from '../ui-button/ui-button';

@Component({
  selector: 'app-ui-pagination',
  standalone: true,
  imports: [LucideAngularModule, UiButton],
  templateUrl: './ui-pagination.html',
})
export class UiPagination {
  @Input({ required: true }) page!: number;
  @Input({ required: true }) totalPages!: number;
  @Input() totalCount: number | null = null;

  @Output() readonly pageChange = new EventEmitter<number>();

  protected readonly icons = { ChevronLeft, ChevronRight };

  protected get canGoPrev(): boolean {
    return this.page > 1;
  }

  protected get canGoNext(): boolean {
    return this.page < this.totalPages;
  }

  protected go(next: number): void {
    if (next < 1 || next > this.totalPages || next === this.page) {
      return;
    }

    this.pageChange.emit(next);
  }
}
