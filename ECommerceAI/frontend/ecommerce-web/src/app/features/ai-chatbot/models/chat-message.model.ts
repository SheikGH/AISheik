import { KnowledgeSource } from './knowledge-answer.model';
import { ChatMetrics } from './chat-response.model';

export type ChatRole = 'user' | 'assistant' | 'system';

/** general = the shopping assistant (/api/ai/chat). faq = answers from the FAQ (/api/knowledge/ask). */
export type ChatAnswerMode = 'general' | 'faq';

export interface ChatHistoryMessage {
  role: ChatRole;
  content: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
  status: 'sent' | 'error';
  model?: string;
  responseTime?: number;
  /** Set on assistant messages that came from the FAQ */
  mode?: ChatAnswerMode;
  /** FAQ answers only: false means the FAQ did not answer the question */
  found?: boolean;
  /** FAQ answers only: the chunks the answer was built from (empty when not found) */
  sources?: KnowledgeSource[];
  /** LangSmith root run id when tracing is on — enables thumbs feedback */
  langsmithRunId?: string;
  /** Set after the customer rates this assistant reply */
  feedbackRating?: 'up' | 'down';
  /** True while a thumbs request is in flight */
  feedbackPending?: boolean;
  /** Optional Phase 8 metrics from ChatResponse.metrics (ids/numbers only). */
  metrics?: ChatMetrics;
  /** Phase 9 HITL: true while this assistant turn is waiting for Approve/Reject. */
  awaitingApproval?: boolean;
  approvalId?: string;
  approvalSummary?: string;
  approvalExpiresAt?: string;
  approvalActionType?: string;
  approvalOrderId?: string;
  /** True while an Approve/Reject request is in flight. */
  approvalPending?: boolean;
  /** Set after the customer decides this pending approval. */
  approvalDecision?: 'approved' | 'rejected';
}
