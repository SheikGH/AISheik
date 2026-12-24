import { Component, Input } from '@angular/core';
import { Product } from '../../../core/models';
import { ProductCard } from '../product-card/product-card';

@Component({
  selector: 'app-product-grid',
  standalone: true,
  imports: [ProductCard],
  templateUrl: './product-grid.html',
})
export class ProductGrid {
  @Input({ required: true }) products!: Product[];
}
