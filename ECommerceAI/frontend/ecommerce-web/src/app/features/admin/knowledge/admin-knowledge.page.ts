import { DatePipe } from '@angular/common';
import { HttpErrorResponse } from '@angular/common/http';
import { Component, DestroyRef, OnInit, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { BookOpen, LucideAngularModule, RefreshCw, Trash2 } from 'lucide-angular';
import { catchError, finalize, forkJoin, of } from 'rxjs';
import { NotificationService } from '../../../core/services/notification.service';
import { UiButton } from '../../../shared/components/ui-button/ui-button';
import { UiConfirmDialog } from '../../../shared/components/ui-confirm-dialog/ui-confirm-dialog';
import { UiEmptyState } from '../../../shared/components/ui-empty-state/ui-empty-state';
import { UiSpinner } from '../../../shared/components/ui-spinner/ui-spinner';
import { IngestReport, KnowledgeDocument, KnowledgeStatus } from './knowledge-admin.models';
import { KnowledgeAdminService } from './knowledge-admin.service';

@Component({
  selector: 'app-admin-knowledge-page',
  standalone: true,
  imports: [
    DatePipe,
    LucideAngularModule,
    UiButton,
    UiConfirmDialog,
    UiEmptyState,
    UiSpinner,
  ],
  templateUrl: './admin-knowledge.page.html',
})
export class AdminKnowledgePage implements OnInit {
  private readonly knowledgeApi = inject(KnowledgeAdminService);
  private readonly notifications = inject(NotificationService);
  private readonly destroyRef = inject(DestroyRef);

  protected readonly icons = { BookOpen, RefreshCw, Trash2 };
  protected readonly loading = signal(true);
  protected readonly ingesting = signal(false);
  protected readonly deleting = signal(false);
  protected readonly status = signal<KnowledgeStatus | null>(null);
  protected readonly documents = signal<KnowledgeDocument[]>([]);
  protected readonly lastReport = signal<IngestReport | null>(null);
  protected readonly deleteTarget = signal<KnowledgeDocument | null>(null);
  protected readonly loadError = signal<string | null>(null);

  ngOnInit(): void {
    this.reload();
  }

  protected reload(): void {
    this.loading.set(true);
    this.loadError.set(null);

    forkJoin({
      status: this.knowledgeApi.getStatus().pipe(catchError(() => of(null))),
      documents: this.knowledgeApi.listDocuments().pipe(
        catchError((error: unknown) => {
          this.loadError.set(this.resolveError(error, 'Could not load FAQ documents.'));
          return of({ documents: [] as KnowledgeDocument[] });
        }),
      ),
    })
      .pipe(
        finalize(() => this.loading.set(false)),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe(({ status, documents }) => {
        this.status.set(status);
        this.documents.set(documents.documents ?? []);
      });
  }

  protected runIngest(): void {
    this.ingesting.set(true);
    this.knowledgeApi
      .ingest()
      .pipe(
        finalize(() => this.ingesting.set(false)),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe({
        next: (report) => {
          this.lastReport.set(report);
          this.notifications.success(
            `Ingest finished: +${report.added.length} added, ${report.updated.length} updated, ${report.unchanged.length} unchanged.`,
          );
          this.reload();
        },
        error: (error: unknown) => {
          this.notifications.error(this.resolveError(error, 'Ingest failed.'));
        },
      });
  }

  protected askDelete(doc: KnowledgeDocument): void {
    this.deleteTarget.set(doc);
  }

  protected cancelDelete(): void {
    this.deleteTarget.set(null);
  }

  protected confirmDelete(): void {
    const target = this.deleteTarget();
    if (!target) {
      return;
    }

    this.deleting.set(true);
    this.knowledgeApi
      .deleteDocument(target.source_path)
      .pipe(
        finalize(() => {
          this.deleting.set(false);
          this.deleteTarget.set(null);
        }),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe({
        next: (result) => {
          this.notifications.success(
            `Removed ${result.chunks_deleted} chunk(s) for ${result.source_path} (disk file kept).`,
          );
          this.reload();
        },
        error: (error: unknown) => {
          this.notifications.error(this.resolveError(error, 'Delete failed.'));
        },
      });
  }

  private resolveError(error: unknown, fallback: string): string {
    if (error instanceof HttpErrorResponse) {
      const body = error.error as { detail?: string } | string | null;
      if (typeof body === 'string' && body.trim()) {
        return body;
      }
      if (body && typeof body === 'object' && typeof body.detail === 'string' && body.detail.trim()) {
        return body.detail;
      }
      if (error.status === 401) {
        return 'Your session has expired. Please log in again as an admin.';
      }
      if (error.status === 403) {
        return 'Admin access is required for this action.';
      }
      if (error.status === 0) {
        return 'Unable to reach the knowledge API through the backend. Please ensure the API is running.';
      }
    }
    return fallback;
  }
}
