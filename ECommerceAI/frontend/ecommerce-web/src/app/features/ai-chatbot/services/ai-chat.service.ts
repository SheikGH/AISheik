import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, computed, inject, signal } from '@angular/core';
import { Observable, catchError, finalize, tap, throwError } from 'rxjs';
import { environment } from '../../../../environments/environment';
import { AuthService } from '../../../core/services/auth.service';
import { ChatAnswerMode, ChatHistoryMessage, ChatMessage } from '../models/chat-message.model';
import { ChatRequest } from '../models/chat-request.model';
import { KnowledgeAnswerResponse } from '../models/knowledge-answer.model';
import {
  AiHealthResponse,
  ApprovalDecisionRequest,
  ApprovalDecisionResponse,
  ChatResponse,
  FeedbackRating,
  FeedbackRequest,
  FeedbackResponse,
} from '../models/chat-response.model';

const MAX_MESSAGE_LENGTH = 8000;

@Injectable({ providedIn: 'root' })
export class AiChatService {
  private readonly http = inject(HttpClient);
  private readonly auth = inject(AuthService);
  private readonly baseUrl = environment.aiApiBaseUrl;
  private readonly knowledgeBaseUrl = environment.knowledgeApiBaseUrl;

  private readonly _isOpen = signal(false);
  private readonly _messages = signal<ChatMessage[]>([]);
  private readonly _conversationId = signal<string | null>(null);
  private readonly _isLoading = signal(false);
  private readonly _error = signal<string | null>(null);
  private readonly _lastFailedMessage = signal<string | null>(null);
  private readonly _health = signal<AiHealthResponse | null>(null);
  private readonly _answerMode = signal<ChatAnswerMode>('general');

  readonly isOpen = this._isOpen.asReadonly();
  readonly messages = this._messages.asReadonly();
  readonly conversationId = this._conversationId.asReadonly();
  readonly isLoading = this._isLoading.asReadonly();
  readonly error = this._error.asReadonly();
  readonly lastFailedMessage = this._lastFailedMessage.asReadonly();
  readonly health = this._health.asReadonly();
  readonly answerMode = this._answerMode.asReadonly();
  readonly hasMessages = computed(() => this._messages().length > 0);
  readonly canRetry = computed(() => !this._isLoading() && this._lastFailedMessage() !== null);
  /** True when the latest assistant turn still needs Approve/Reject. */
  readonly hasPendingApproval = computed(() =>
    this._messages().some(
      (item) =>
        item.role === 'assistant' &&
        item.awaitingApproval === true &&
        !!item.approvalId &&
        !item.approvalDecision,
    ),
  );

  open(): void {
    this._isOpen.set(true);
    if (!this._health()) {
      this.checkHealth().subscribe({ error: () => undefined });
    }
  }

  close(): void {
    this._isOpen.set(false);
  }

  toggle(): void {
    if (this._isOpen()) {
      this.close();
    } else {
      this.open();
    }
  }

  /** Switch between the shopping assistant and FAQ answers. Not allowed while a message is in flight. */
  setAnswerMode(mode: ChatAnswerMode): void {
    if (this._isLoading()) {
      return;
    }
    this._answerMode.set(mode);
  }

  checkHealth(): Observable<AiHealthResponse> {
    return this.http.get<AiHealthResponse>(`${this.baseUrl}/health`).pipe(
      tap((health) => this._health.set(health)),
      catchError((error: unknown) => {
        this._health.set({
          status: 'degraded',
          ollama_status: 'unavailable',
          model: 'unknown',
        });
        return throwError(() => error);
      }),
    );
  }

  sendMessage(rawMessage: string): Observable<unknown> | null {
    const trimmed = rawMessage.trim();
    if (!trimmed) {
      this._error.set('Please enter a message before sending.');
      return null;
    }

    if (trimmed.length > MAX_MESSAGE_LENGTH) {
      this._error.set(`Message cannot exceed ${MAX_MESSAGE_LENGTH} characters.`);
      return null;
    }

    if (!this.auth.isAuthenticated()) {
      this._error.set('Please log in to use the AI assistant.');
      return null;
    }

    if (this._isLoading()) {
      return null;
    }

    if (this.hasPendingApproval()) {
      this._error.set('Please Approve or Reject the pending action before sending another message.');
      return null;
    }

    // Step 1: read the history BEFORE the new question is added, so it is not sent twice
    const history = this.buildHistory();

    // Step 2: show the question and start the loading state
    const userMessage = this.startTurn(trimmed);

    // Step 3: ask the right service for the current mode
    const answer$: Observable<unknown> =
      this._answerMode() === 'faq' ? this.askFaq(trimmed) : this.askGeneral(trimmed, history);

    // Step 4: one place for errors (mark the question, offer retry) and for "not loading any more"
    return answer$.pipe(
      catchError((error: unknown) => {
        this._messages.update((items) =>
          items.map((item) => (item.id === userMessage.id ? { ...item, status: 'error' } : item)),
        );
        this._lastFailedMessage.set(trimmed);
        this._error.set(this.resolveErrorMessage(error));
        return throwError(() => error);
      }),
      finalize(() => {
        this._isLoading.set(false);
      }),
    );
  }

  retryLastMessage(): Observable<unknown> | null {
    const failedMessage = this._lastFailedMessage();
    if (!failedMessage || this._isLoading()) {
      return null;
    }

    // Remove the failed user bubble before re-sending
    this._messages.update((items) => {
      const lastIndex = items.length - 1;
      if (lastIndex >= 0 && items[lastIndex].role === 'user' && items[lastIndex].status === 'error') {
        return items.slice(0, lastIndex);
      }
      return items;
    });

    return this.sendMessage(failedMessage);
  }

  clearConversation(): void {
    this._messages.set([]);
    this._conversationId.set(null);
    this._error.set(null);
    this._lastFailedMessage.set(null);
  }

  /** General chat: the shopping assistant, with the conversation history. */
  private askGeneral(trimmed: string, history: ChatHistoryMessage[]): Observable<ChatResponse> {
    const payload: ChatRequest = {
      message: trimmed,
      conversation_id: this._conversationId(),
      conversation_history: history.length > 0 ? history : undefined,
    };

    return this.http.post<ChatResponse>(`${this.baseUrl}/chat`, payload).pipe(
      tap((response) => {
        this._conversationId.set(response.conversation_id);
        const sources = response.found === false ? [] : (response.sources ?? []);
        const awaiting = response.awaiting_approval === true && !!response.approval_id;
        this.addAssistantMessage({
          content: response.assistant_message,
          model: response.model,
          responseTime: response.response_time,
          // Show source cards when the LangGraph turn used FAQ evidence
          mode: sources.length > 0 || response.found === false ? 'faq' : 'general',
          found: response.found ?? undefined,
          sources,
          langsmithRunId: response.langsmith_run_id ?? undefined,
          metrics: response.metrics ?? undefined,
          awaitingApproval: awaiting || undefined,
          approvalId: awaiting ? (response.approval_id ?? undefined) : undefined,
          approvalSummary: awaiting ? (response.approval_summary ?? undefined) : undefined,
          approvalExpiresAt: awaiting ? (response.approval_expires_at ?? undefined) : undefined,
          approvalActionType: awaiting ? (response.approval_action_type ?? undefined) : undefined,
          approvalOrderId: awaiting ? (response.approval_order_id ?? undefined) : undefined,
        });
      }),
    );
  }

  /** Approve or reject a paused consequential (simulated) action. */
  submitApprovalDecision(
    messageId: string,
    approved: boolean,
    reviewerNote?: string,
  ): Observable<ApprovalDecisionResponse> | null {
    const message = this._messages().find((item) => item.id === messageId);
    const conversationId = this._conversationId()?.trim();
    const approvalId = message?.approvalId?.trim();

    if (
      !message ||
      message.role !== 'assistant' ||
      !message.awaitingApproval ||
      !approvalId ||
      !conversationId ||
      message.approvalDecision ||
      message.approvalPending ||
      this._isLoading()
    ) {
      return null;
    }

    if (!this.auth.isAuthenticated()) {
      this._error.set('Please log in to approve or reject this action.');
      return null;
    }

    this.patchMessage(messageId, { approvalPending: true });
    this._error.set(null);
    this._isLoading.set(true);

    const payload: ApprovalDecisionRequest = {
      conversation_id: conversationId,
      approval_id: approvalId,
      approved,
      reviewer_note: reviewerNote?.trim() || undefined,
    };

    return this.http.post<ApprovalDecisionResponse>(`${this.baseUrl}/approvals/decision`, payload).pipe(
      tap((response) => {
        this.patchMessage(messageId, {
          approvalPending: false,
          awaitingApproval: false,
          approvalDecision: approved ? 'approved' : 'rejected',
        });
        this.addAssistantMessage({
          content: response.assistant_message,
          model: message.model,
        });
      }),
      catchError((error: unknown) => {
        this.patchMessage(messageId, { approvalPending: false });
        this._error.set(this.resolveErrorMessage(error));
        return throwError(() => error);
      }),
      finalize(() => {
        this._isLoading.set(false);
      }),
    );
  }

  /** Thumbs-up/down for one assistant message that has a LangSmith run id. */
  submitFeedback(messageId: string, rating: FeedbackRating, comment?: string): Observable<FeedbackResponse> | null {
    const message = this._messages().find((item) => item.id === messageId);
    const runId = message?.langsmithRunId?.trim();
    if (!message || message.role !== 'assistant' || !runId || message.feedbackRating || message.feedbackPending) {
      return null;
    }

    this.patchMessage(messageId, { feedbackPending: true });

    const payload: FeedbackRequest = {
      run_id: runId,
      rating,
      comment: comment?.trim() || undefined,
    };

    return this.http.post<FeedbackResponse>(`${this.baseUrl}/feedback`, payload).pipe(
      tap((response) => {
        this.patchMessage(messageId, {
          feedbackPending: false,
          feedbackRating: response.accepted ? rating : undefined,
        });
      }),
      catchError((error: unknown) => {
        this.patchMessage(messageId, { feedbackPending: false });
        return throwError(() => error);
      }),
    );
  }

  /** FAQ answers: one question, no history. The answer comes with its sources. */
  private askFaq(trimmed: string): Observable<KnowledgeAnswerResponse> {
    return this.http.post<KnowledgeAnswerResponse>(`${this.knowledgeBaseUrl}/ask`, { question: trimmed }).pipe(
      tap((answer) => {
        this.addAssistantMessage({
          content: answer.answer,
          mode: 'faq',
          found: answer.found,
          sources: answer.found ? answer.sources : [],
        });
      }),
    );
  }

  /** Show the customer's question and switch on the loading state. Returns the new message. */
  private startTurn(trimmed: string): ChatMessage {
    const userMessage: ChatMessage = {
      id: this.createMessageId(),
      role: 'user',
      content: trimmed,
      timestamp: new Date(),
      status: 'sent',
    };

    this._messages.update((items) => [...items, userMessage]);
    this._error.set(null);
    this._lastFailedMessage.set(null);
    this._isLoading.set(true);
    return userMessage;
  }

  private addAssistantMessage(fields: Partial<ChatMessage> & { content: string }): void {
    const assistantMessage: ChatMessage = {
      id: this.createMessageId(),
      role: 'assistant',
      timestamp: new Date(),
      status: 'sent',
      ...fields,
    };
    this._messages.update((items) => [...items, assistantMessage]);
  }

  private patchMessage(messageId: string, patch: Partial<ChatMessage>): void {
    this._messages.update((items) =>
      items.map((item) => (item.id === messageId ? { ...item, ...patch } : item)),
    );
  }

  private buildHistory(): ChatHistoryMessage[] {
    return this._messages()
      .filter((item) => item.status === 'sent')
      .map((item) => ({
        role: item.role,
        content: item.content,
      }));
  }

  private createMessageId(): string {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
      return crypto.randomUUID();
    }
    return `msg-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
  }

  private resolveErrorMessage(error: unknown): string {
    if (error instanceof HttpErrorResponse) {
      if (error.status === 401) {
        return 'Your session has expired or you are not signed in. Please log in again to use the AI assistant.';
      }
      const body = error.error as { detail?: string } | string | null;
      if (typeof body === 'string' && body.trim()) {
        return body;
      }
      if (body && typeof body === 'object' && typeof body.detail === 'string' && body.detail.trim()) {
        return body.detail;
      }
      if (error.status === 0) {
        return 'Unable to reach the AI service through the backend API. Please ensure you are signed in and the API is running.';
      }
      if (error.status === 504) {
        return 'The chat request timed out before a complete answer was ready. Please try again.';
      }
      if (error.status === 499) {
        return 'The chat request was cancelled because the connection closed.';
      }
      if (error.status === 503) {
        return 'Ollama is currently unavailable. Please make sure Ollama is running locally.';
      }
      if (error.status === 404) {
        return 'Configured AI model is not available in Ollama.';
      }
    }

    return 'Something went wrong while contacting the AI assistant. Please try again.';
  }
}
