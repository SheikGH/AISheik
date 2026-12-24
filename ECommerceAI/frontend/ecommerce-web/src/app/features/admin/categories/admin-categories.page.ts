import { DatePipe } from '@angular/common';
import { Component, inject, OnInit, signal } from '@angular/core';
import { FormBuilder, ReactiveFormsModule, Validators } from '@angular/forms';
import { LucideAngularModule, Pencil, Plus, Trash2 } from 'lucide-angular';
import { finalize } from 'rxjs';
import { CATEGORY_FIELD_LIMITS } from '../../../core/config/app.constants';
import { Category } from '../../../core/models';
import { CategoryService } from '../../../core/services/category.service';
import { NotificationService } from '../../../core/services/notification.service';
import { UiButton } from '../../../shared/components/ui-button/ui-button';
import { UiConfirmDialog } from '../../../shared/components/ui-confirm-dialog/ui-confirm-dialog';
import { UiEmptyState } from '../../../shared/components/ui-empty-state/ui-empty-state';
import { UiSpinner } from '../../../shared/components/ui-spinner/ui-spinner';

@Component({
  selector: 'app-admin-categories-page',
  standalone: true,
  imports: [
    DatePipe,
    ReactiveFormsModule,
    LucideAngularModule,
    UiButton,
    UiConfirmDialog,
    UiEmptyState,
    UiSpinner,
  ],
  templateUrl: './admin-categories.page.html',
})
export class AdminCategoriesPage implements OnInit {
  private readonly categoriesApi = inject(CategoryService);
  private readonly notifications = inject(NotificationService);
  private readonly fb = inject(FormBuilder);

  protected readonly icons = { Plus, Pencil, Trash2 };
  protected readonly limits = CATEGORY_FIELD_LIMITS;

  protected readonly loading = signal(true);
  protected readonly saving = signal(false);
  protected readonly categories = signal<Category[]>([]);
  protected readonly editingId = signal<number | null>(null);
  protected readonly deleteTarget = signal<Category | null>(null);
  protected readonly deleting = signal(false);

  protected readonly form = this.fb.nonNullable.group({
    name: ['', [Validators.required, Validators.maxLength(CATEGORY_FIELD_LIMITS.nameMax)]],
    description: ['', [Validators.maxLength(CATEGORY_FIELD_LIMITS.descriptionMax)]],
    isActive: [true],
  });

  ngOnInit(): void {
    this.reload();
  }

  protected startCreate(): void {
    this.editingId.set(null);
    this.form.reset({ name: '', description: '', isActive: true });
  }

  protected startEdit(category: Category): void {
    this.editingId.set(category.id);
    this.form.reset({
      name: category.name,
      description: category.description ?? '',
      isActive: category.isActive,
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
    };

    this.saving.set(true);
    const request$ =
      this.editingId() === null
        ? this.categoriesApi.create(payload)
        : this.categoriesApi.update(this.editingId()!, {
            ...payload,
            isActive: raw.isActive,
          });

    request$.pipe(finalize(() => this.saving.set(false))).subscribe({
      next: () => {
        this.notifications.success(this.editingId() === null ? 'Category created.' : 'Category updated.');
        this.startCreate();
        this.reload();
      },
      error: () => undefined,
    });
  }

  protected askDelete(category: Category): void {
    this.deleteTarget.set(category);
  }

  protected cancelDelete(): void {
    this.deleteTarget.set(null);
  }

  protected confirmDelete(): void {
    const category = this.deleteTarget();
    if (!category) {
      return;
    }

    this.deleting.set(true);
    this.categoriesApi
      .delete(category.id)
      .pipe(finalize(() => this.deleting.set(false)))
      .subscribe({
        next: () => {
          this.notifications.success(`Deleted ${category.name}.`);
          this.deleteTarget.set(null);
          if (this.editingId() === category.id) {
            this.startCreate();
          }
          this.reload();
        },
        error: () => undefined,
      });
  }

  private reload(): void {
    this.loading.set(true);
    this.categoriesApi
      .getAll()
      .pipe(finalize(() => this.loading.set(false)))
      .subscribe({
        next: (categories) => this.categories.set(categories),
        error: () => this.categories.set([]),
      });
  }
}
