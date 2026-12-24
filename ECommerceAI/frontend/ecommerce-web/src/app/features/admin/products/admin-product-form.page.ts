import { Component, DestroyRef, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import {
  FormBuilder,
  FormsModule,
  ReactiveFormsModule,
  Validators,
} from '@angular/forms';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';
import { catchError, finalize, map, of, switchMap, tap } from 'rxjs';
import { PRODUCT_FIELD_LIMITS } from '../../../core/config/app.constants';
import { Category } from '../../../core/models';
import { CategoryService } from '../../../core/services/category.service';
import { NotificationService } from '../../../core/services/notification.service';
import { ProductService } from '../../../core/services/product.service';
import { UiButton } from '../../../shared/components/ui-button/ui-button';
import { UiSpinner } from '../../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-admin-product-form-page',
  standalone: true,
  imports: [FormsModule, ReactiveFormsModule, RouterLink, UiButton, UiSpinner],
  templateUrl: './admin-product-form.page.html',
})
export class AdminProductFormPage {
  private readonly fb = inject(FormBuilder);
  private readonly productsApi = inject(ProductService);
  private readonly categoriesApi = inject(CategoryService);
  private readonly notifications = inject(NotificationService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly limits = PRODUCT_FIELD_LIMITS;
  protected readonly loading = signal(true);
  protected readonly saving = signal(false);
  protected readonly categories = signal<Category[]>([]);
  protected readonly productId = signal<number | null>(null);
  protected readonly isEdit = computed(() => this.productId() !== null);

  protected readonly form = this.fb.nonNullable.group({
    name: ['', [Validators.required, Validators.maxLength(PRODUCT_FIELD_LIMITS.nameMax)]],
    description: ['', [Validators.maxLength(PRODUCT_FIELD_LIMITS.descriptionMax)]],
    price: [0, [Validators.required, Validators.min(0.01)]],
    stockQuantity: [0, [Validators.required, Validators.min(0)]],
    categoryId: [0, [Validators.required, Validators.min(1)]],
    imageUrl: ['', [Validators.maxLength(PRODUCT_FIELD_LIMITS.imageUrlMax)]],
    isActive: [true],
  });

  constructor() {
    this.categoriesApi
      .getAll()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (categories) => this.categories.set(categories),
      });

    this.route.paramMap
      .pipe(
        map((params) => params.get('id')),
        tap(() => this.loading.set(true)),
        switchMap((rawId) => {
          if (!rawId) {
            this.productId.set(null);
            this.form.reset({
              name: '',
              description: '',
              price: 0,
              stockQuantity: 0,
              categoryId: 0,
              imageUrl: '',
              isActive: true,
            });
            return of(null);
          }

          const id = Number(rawId);
          this.productId.set(id);
          return this.productsApi.getById(id).pipe(catchError(() => of(null)));
        }),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe((product) => {
        if (product) {
          this.form.patchValue({
            name: product.name,
            description: product.description ?? '',
            price: product.price,
            stockQuantity: product.stockQuantity,
            categoryId: product.categoryId,
            imageUrl: product.imageUrl ?? '',
            isActive: product.isActive,
          });
        } else if (this.productId() !== null) {
          this.notifications.error('Product was not found.');
          void this.router.navigate(['/admin/products']);
        }
        this.loading.set(false);
      });
  }

  protected submit(): void {
    this.form.markAllAsTouched();
    if (this.form.invalid) {
      return;
    }

    const raw = this.form.getRawValue();
    const payload = {
      name: raw.name.trim(),
      description: raw.description.trim() || null,
      price: Number(raw.price),
      stockQuantity: Number(raw.stockQuantity),
      categoryId: Number(raw.categoryId),
      imageUrl: raw.imageUrl.trim() || null,
    };

    this.saving.set(true);
    const request$ =
      this.productId() === null
        ? this.productsApi.create(payload)
        : this.productsApi.update(this.productId()!, {
            ...payload,
            isActive: raw.isActive,
          });

    request$.pipe(finalize(() => this.saving.set(false))).subscribe({
      next: () => {
        this.notifications.success(this.isEdit() ? 'Product updated.' : 'Product created.');
        void this.router.navigate(['/admin/products']);
      },
      error: () => undefined,
    });
  }

  protected controlInvalid(name: keyof typeof this.form.controls): boolean {
    const control = this.form.controls[name];
    return control.invalid && control.touched;
  }
}
