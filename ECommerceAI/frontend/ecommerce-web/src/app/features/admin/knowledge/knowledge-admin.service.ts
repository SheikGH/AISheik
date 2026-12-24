import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { environment } from '../../../../environments/environment';
import {
  DeleteDocumentResponse,
  IngestReport,
  KnowledgeDocumentsResponse,
  KnowledgeStatus,
} from './knowledge-admin.models';

/** Knowledge admin calls go to ASP.NET; the auth interceptor attaches the admin's JWT. */
@Injectable({ providedIn: 'root' })
export class KnowledgeAdminService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = environment.knowledgeApiBaseUrl;

  getStatus(): Observable<KnowledgeStatus> {
    return this.http.get<KnowledgeStatus>(`${this.baseUrl}/status`);
  }

  listDocuments(): Observable<KnowledgeDocumentsResponse> {
    return this.http.get<KnowledgeDocumentsResponse>(`${this.baseUrl}/documents`);
  }

  ingest(): Observable<IngestReport> {
    return this.http.post<IngestReport>(`${this.baseUrl}/ingest`, {});
  }

  deleteDocument(sourcePath: string): Observable<DeleteDocumentResponse> {
    return this.http.delete<DeleteDocumentResponse>(`${this.baseUrl}/documents`, {
      params: { source_path: sourcePath },
    });
  }
}
