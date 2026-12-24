import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { environment } from '../../../../environments/environment';
import { KnowledgeAdminService } from './knowledge-admin.service';

describe('KnowledgeAdminService', () => {
  let service: KnowledgeAdminService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    service = TestBed.inject(KnowledgeAdminService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('loads status and documents without an admin key', () => {
    service.getStatus().subscribe((status) => {
      expect(status.document_count).toBe(6);
    });
    httpMock.expectOne(`${environment.knowledgeApiBaseUrl}/status`).flush({
      chroma_status: 'ok',
      collection: 'ecommerce_faq',
      document_count: 6,
      chunk_count: 7,
      embedding_status: 'ready',
    });

    service.listDocuments().subscribe((body) => {
      expect(body.documents.length).toBe(1);
    });
    httpMock.expectOne(`${environment.knowledgeApiBaseUrl}/documents`).flush({
      documents: [
        {
          source: 'shipping-faq.md',
          source_path: 'faq/shipping-faq.md',
          document_type: 'faq',
          ingested_at: '2026-01-01T00:00:00Z',
          chunk_count: 2,
        },
      ],
    });
  });

  it('calls ingest and delete without an X-Admin-Key header (JWT comes from the interceptor)', () => {
    service.ingest().subscribe();
    const ingestReq = httpMock.expectOne(`${environment.knowledgeApiBaseUrl}/ingest`);
    expect(ingestReq.request.method).toBe('POST');
    expect(ingestReq.request.headers.has('X-Admin-Key')).toBe(false);
    ingestReq.flush({
      added: [],
      updated: [],
      unchanged: ['faq/shipping-faq.md'],
      errors: [],
      duplicates: [],
      stale: [],
    });

    service.deleteDocument('faq/shipping-faq.md').subscribe();
    const deleteReq = httpMock.expectOne(
      (req) =>
        req.method === 'DELETE' &&
        req.url === `${environment.knowledgeApiBaseUrl}/documents` &&
        req.params.get('source_path') === 'faq/shipping-faq.md',
    );
    expect(deleteReq.request.headers.has('X-Admin-Key')).toBe(false);
    deleteReq.flush({ source_path: 'faq/shipping-faq.md', chunks_deleted: 2 });
  });
});
