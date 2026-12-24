/** One FAQ chunk the answer was built from (matches the Python KnowledgeSource schema). */
export interface KnowledgeSource {
  source: string;
  source_path: string;
  document_type: string;
  chunk_index: number;
  /** Cosine similarity, 0 to 1. Higher means closer to the question. */
  score: number;
  excerpt: string;
  /** Optional 1-based citation marker matching [n] in the answer text. */
  citation_index?: number | null;
  /** Optional Chroma chunk id. */
  chunk_id?: string | null;
}

/** Response of POST /api/knowledge/ask. */
export interface KnowledgeAnswerResponse {
  answer: string;
  /** true: answer is supported by `sources`. false: the FAQ does not answer it. */
  found: boolean;
  sources: KnowledgeSource[];
}
