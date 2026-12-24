import { KnowledgeSource } from './knowledge-answer.model';

/** Phase 8 Unit 3 operational metrics (optional; ignore when absent). */
export interface ChatTokenMetrics {
  prompt?: number | null;
  completion?: number | null;
  total?: number | null;
  source?: string | null;
}

/** Phase 10 Unit 4B: optional RAG path counters (no chunk text). */
export interface RagPathMetrics {
  retrieval_strategy?: string | null;
  chunks_retrieved?: number | null;
  chunks_selected?: number | null;
  rerank_mode?: string | null;
  rerank_fallback?: boolean | null;
  citation_status?: string | null;
  embedding_model?: string | null;
  index_status?: string | null;
}

export interface McpToolPathMetrics {
  name: string;
  outcome: string;
}

export interface McpPathMetrics {
  tools?: McpToolPathMetrics[];
}

export interface AgentPathMetrics {
  plan_status?: string | null;
  execution_status?: string | null;
  task_count?: number | null;
  approval_required?: boolean | null;
}

/** Phase 10 Unit 4C: role + configured model per call (no invented tokens). */
export interface ModelCallMetrics {
  role: string;
  model?: string | null;
  duration_ms?: number | null;
}

export interface ChatMetrics {
  correlation_id?: string | null;
  route?: string | null;
  /** Phase 10 Unit 6B: primary prompt version id for the route (never prompt text). */
  prompt_version?: string | null;
  prompt_versions?: Record<string, string> | null;
  models?: Record<string, string> | null;
  stages_ms?: Record<string, number>;
  tokens?: ChatTokenMetrics;
  model_calls?: number;
  tokens_complete?: boolean;
  errors?: string[];
  rag?: RagPathMetrics | null;
  mcp?: McpPathMetrics | null;
  agent?: AgentPathMetrics | null;
  calls?: ModelCallMetrics[] | null;
}

export interface ChatResponse {
  conversation_id: string;
  user_message: string;
  assistant_message: string;
  model: string;
  response_time: number;
  /** FAQ chunks that support the answer when the turn used RAG (empty otherwise). */
  sources?: KnowledgeSource[];
  /** true/false for FAQ-backed turns; null/undefined for general or catalog-only turns. */
  found?: boolean | null;
  /** Present when LangSmith tracing captured a root run for this turn. */
  langsmith_run_id?: string | null;
  /** Additive operational metrics from the AI service (may be omitted by older servers). */
  metrics?: ChatMetrics | null;
  /** Phase 9 Unit 5/6: HITL pause fields (present when a consequential action needs Approve/Reject). */
  awaiting_approval?: boolean | null;
  approval_id?: string | null;
  approval_summary?: string | null;
  approval_expires_at?: string | null;
  approval_action_type?: string | null;
  approval_order_id?: string | null;
}

export interface ApprovalDecisionRequest {
  conversation_id: string;
  approval_id: string;
  approved: boolean;
  reviewer_note?: string;
}

export interface ApprovalDecisionResponse {
  conversation_id: string;
  approval_id: string;
  approved: boolean;
  status: string;
  assistant_message: string;
  simulated?: boolean;
}

export type FeedbackRating = 'up' | 'down';

export interface FeedbackRequest {
  run_id: string;
  rating: FeedbackRating;
  comment?: string;
}

export interface FeedbackResponse {
  accepted: boolean;
  key: string;
  detail?: string | null;
}

export interface AiHealthResponse {
  status: 'ok' | 'degraded';
  ollama_status: 'connected' | 'unavailable';
  model: string;
}
