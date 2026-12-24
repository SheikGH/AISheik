import { Component, Input } from '@angular/core';

@Component({
  selector: 'app-page-placeholder',
  standalone: true,
  templateUrl: './page-placeholder.html',
})
export class PagePlaceholder {
  @Input({ required: true }) title!: string;
  @Input() description = 'This screen will be completed in a later phase.';
  @Input() phaseHint = '';
}
