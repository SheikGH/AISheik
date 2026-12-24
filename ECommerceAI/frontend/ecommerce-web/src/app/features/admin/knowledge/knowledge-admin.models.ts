/** Matches ai-service KnowledgeStatusResponse. */
export interface KnowledgeStatus {
  chroma_status: 'ok' | 'needs_reindex' | 'unavailable';
  collection: string;
  document_count: number;
  chunk_count: number;
  embedding_status: 'ready' | 'model_missing' | 'unavailable';
}

/** Matches ai-service KnowledgeDocument. */
export interface KnowledgeDocument {
  source: string;
  source_path: string;
  document_type: string;
  ingested_at: string;
  chunk_count: number;
}

export interface KnowledgeDocumentsResponse {
  documents: KnowledgeDocument[];
}

export interface FileProblem {
  source_path: string;
  reason: string;
}

export interface DuplicateFile {
  source_path: string;
  same_as: string;
}

/** Matches ai-service IngestReportResponse. */
export interface IngestReport {
  added: string[];
  updated: string[];
  unchanged: string[];
  errors: FileProblem[];
  duplicates: DuplicateFile[];
  stale: string[];
}

export interface DeleteDocumentResponse {
  source_path: string;
  chunks_deleted: number;
}
