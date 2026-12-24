import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { environment } from '../../../../environments/environment';
import { AuthService } from '../../../core/services/auth.service';
import { AiChatService } from './ai-chat.service';

describe('AiChatService', () => {
  let service: AiChatService;
  let httpMock: HttpTestingController;
  let authenticated: boolean;
  const authMock = {
    isAuthenticated: () => authenticated,
    getToken: () => (authenticated ? 'test-token' : null),
  };

  beforeEach(() => {
    authenticated = true;
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        // A signed-in customer: the interceptor (not under test here) would attach the JWT
        { provide: AuthService, useValue: authMock },
      ],
    });

    service = TestBed.inject(AiChatService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('checks AI service health', () => {
    service.checkHealth().subscribe((res) => {
      expect(res.status).toBe('ok');
      expect(res.ollama_status).toBe('connected');
    });

    const req = httpMock.expectOne(`${environment.aiApiBaseUrl}/health`);
    expect(req.request.method).toBe('GET');
    req.flush({ status: 'ok', ollama_status: 'connected', model: 'llama3.2:3b' });

    expect(service.health()?.status).toBe('ok');
  });

  it('sends a message and maintains conversation ID and history across turns', () => {
    // First message
    service.sendMessage('Hello')?.subscribe();
    expect(service.isLoading()).toBe(true);

    const req1 = httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`);
    expect(req1.request.method).toBe('POST');
    expect(req1.request.body).toEqual({
      message: 'Hello',
      conversation_id: null,
      conversation_history: undefined,
    });
    req1.flush({
      conversation_id: 'conv-123',
      user_message: 'Hello',
      assistant_message: 'Hi! How can I help?',
      model: 'llama3.2:3b',
      response_time: 0.42,
    });

    expect(service.isLoading()).toBe(false);
    expect(service.conversationId()).toBe('conv-123');
    expect(service.messages().length).toBe(2);

    // Second message in same conversation
    service.sendMessage('Tell me about laptops')?.subscribe();
    const req2 = httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`);
    expect(req2.request.body).toEqual({
      message: 'Tell me about laptops',
      conversation_id: 'conv-123',
      conversation_history: [
        { role: 'user', content: 'Hello' },
        { role: 'assistant', content: 'Hi! How can I help?' },
      ],
    });
    req2.flush({
      conversation_id: 'conv-123',
      user_message: 'Tell me about laptops',
      assistant_message: 'Laptops vary by CPU, RAM, and screen size.',
      model: 'llama3.2:3b',
      response_time: 0.65,
    });

    expect(service.messages().length).toBe(4);
  });

  it('rejects empty user input without calling the API', () => {
    const result = service.sendMessage('   ');
    expect(result).toBeNull();
    expect(service.error()).toBe('Please enter a message before sending.');
    expect(service.messages().length).toBe(0);
  });

  it('asks the user to log in and does not call the API when signed out', () => {
    authenticated = false;

    const result = service.sendMessage('Hello');

    expect(result).toBeNull();
    expect(service.error()).toBe('Please log in to use the AI assistant.');
    expect(service.messages().length).toBe(0);
    expect(service.isLoading()).toBe(false);
  });

  it('shows a sign-in message on HTTP 401', () => {
    service.sendMessage('Hello')?.subscribe({ error: () => undefined });

    httpMock
      .expectOne(`${environment.aiApiBaseUrl}/chat`)
      .flush({}, { status: 401, statusText: 'Unauthorized' });

    expect(service.error()).toContain('log in');
    expect(service.canRetry()).toBe(true);
  });

  it('handles API unavailable errors and supports retry', () => {
    service.sendMessage('Test message')?.subscribe({ error: () => undefined });

    const req1 = httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`);
    req1.flush({ detail: 'Ollama is unavailable.' }, { status: 503, statusText: 'Service Unavailable' });

    expect(service.error()).toBe('Ollama is unavailable.');
    expect(service.canRetry()).toBe(true);
    expect(service.messages()[0].status).toBe('error');

    // Retry
    service.retryLastMessage()?.subscribe();
    const req2 = httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`);
    req2.flush({
      conversation_id: 'conv-retry',
      user_message: 'Test message',
      assistant_message: 'Recovered!',
      model: 'llama3.2:3b',
      response_time: 0.3,
    });

    expect(service.error()).toBeNull();
    expect(service.canRetry()).toBe(false);
    expect(service.messages().length).toBe(2);
    expect(service.messages()[1].content).toBe('Recovered!');
  });

  it('clears conversation state for a new conversation', () => {
    service.sendMessage('Hi')?.subscribe();
    httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`).flush({
      conversation_id: 'conv-1',
      user_message: 'Hi',
      assistant_message: 'Hello!',
      model: 'llama3.2:3b',
      response_time: 0.2,
    });

    service.clearConversation();
    expect(service.messages().length).toBe(0);
    expect(service.conversationId()).toBeNull();
    expect(service.error()).toBeNull();
  });

  // --- FAQ answers (RAG Phase F) ---

  it('starts in general mode, so messages still go to the shopping chat', () => {
    expect(service.answerMode()).toBe('general');
  });

  it('FAQ mode sends one question to the knowledge endpoint, without history', () => {
    // Step 1: a general turn first, so there is history that FAQ mode must NOT send
    service.sendMessage('Hello')?.subscribe();
    httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`).flush({
      conversation_id: 'conv-9',
      user_message: 'Hello',
      assistant_message: 'Hi!',
      model: 'llama3.2:3b',
      response_time: 0.1,
    });

    // Step 2: switch to FAQ answers and ask
    service.setAnswerMode('faq');
    service.sendMessage('How long does standard shipping take?')?.subscribe();
    const req = httpMock.expectOne(`${environment.knowledgeApiBaseUrl}/ask`);

    // Step 3: the body is just the question
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ question: 'How long does standard shipping take?' });

    // Step 4: the answer comes back with one source
    req.flush({
      answer: 'Standard shipping takes 3 to 5 business days inside the country.',
      found: true,
      sources: [
        {
          source: 'shipping-faq.md',
          source_path: 'faq/shipping-faq.md',
          document_type: 'faq',
          chunk_index: 0,
          score: 0.735,
          excerpt: 'Standard shipping takes 3 to 5 business days inside the country.',
        },
      ],
    });

    // Step 5: the assistant message (index 3: hello, hi, shipping question, answer) is marked as an FAQ answer with its source
    const answer = service.messages()[3];
    expect(answer.role).toBe('assistant');
    expect(answer.mode).toBe('faq');
    expect(answer.found).toBe(true);
    expect(answer.sources?.[0].source).toBe('shipping-faq.md');
    expect(service.isLoading()).toBe(false);
  });

  it('an answer the FAQ does not support shows no sources', () => {
    service.setAnswerMode('faq');
    service.sendMessage('Do you sell shoes?')?.subscribe();

    httpMock.expectOne(`${environment.knowledgeApiBaseUrl}/ask`).flush({
      answer: 'I could not find this in our FAQ documents. Please contact support for help.',
      found: false,
      sources: [],
    });

    const answer = service.messages()[1];
    expect(answer.mode).toBe('faq');
    expect(answer.found).toBe(false);
    expect(answer.sources).toEqual([]);
  });

  it('FAQ errors use the same error banner and retry as general chat', () => {
    service.setAnswerMode('faq');
    service.sendMessage('How long?')?.subscribe({ error: () => undefined });

    httpMock
      .expectOne(`${environment.knowledgeApiBaseUrl}/ask`)
      .flush({ detail: 'Ollama is unavailable. Ensure it is running locally.' }, { status: 503, statusText: 'Unavailable' });

    expect(service.error()).toBe('Ollama is unavailable. Ensure it is running locally.');
    expect(service.canRetry()).toBe(true);
    expect(service.messages()[0].status).toBe('error');

    service.retryLastMessage()?.subscribe();
    httpMock.expectOne(`${environment.knowledgeApiBaseUrl}/ask`).flush({
      answer: 'Standard shipping takes 3 to 5 business days inside the country.',
      found: true,
      sources: [],
    });
    expect(service.error()).toBeNull();
    expect(service.messages().length).toBe(2);
  });

  it('the answer mode cannot change while a message is loading', () => {
    service.sendMessage('Hello')?.subscribe();
    expect(service.isLoading()).toBe(true);

    service.setAnswerMode('faq');
    expect(service.answerMode()).toBe('general');

    httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`).flush({
      conversation_id: 'conv-2',
      user_message: 'Hello',
      assistant_message: 'Hi!',
      model: 'llama3.2:3b',
      response_time: 0.1,
    });
    service.setAnswerMode('faq');
    expect(service.answerMode()).toBe('faq');
  });

  it('stores langsmith_run_id and posts thumbs feedback', () => {
    service.sendMessage('How long is shipping?')?.subscribe();
    httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`).flush({
      conversation_id: 'conv-fb',
      user_message: 'How long is shipping?',
      assistant_message: '3 to 5 business days.',
      model: 'llama3.2:3b',
      response_time: 0.4,
      langsmith_run_id: 'run-123',
    });

    const assistant = service.messages()[1];
    expect(assistant.langsmithRunId).toBe('run-123');

    service.submitFeedback(assistant.id, 'up')?.subscribe();
    const req = httpMock.expectOne(`${environment.aiApiBaseUrl}/feedback`);
    expect(req.request.body).toEqual({
      run_id: 'run-123',
      rating: 'up',
      comment: undefined,
    });
    req.flush({ accepted: true, key: 'user_thumb', detail: null });

    expect(service.messages()[1].feedbackRating).toBe('up');
  });

  it('stores HITL pause fields and posts approval decisions', () => {
    service.sendMessage('Please cancel order 42')?.subscribe();
    httpMock.expectOne(`${environment.aiApiBaseUrl}/chat`).flush({
      conversation_id: 'conv-hitl',
      user_message: 'Please cancel order 42',
      assistant_message: 'Human approval is required.',
      model: 'llama3.2:3b',
      response_time: 0.2,
      awaiting_approval: true,
      approval_id: 'appr-42',
      approval_summary: 'Requested action: cancel_order | Order: 42',
      approval_action_type: 'cancel_order',
      approval_order_id: '42',
      approval_expires_at: '2099-01-01T00:00:00+00:00',
    });

    const pending = service.messages()[1];
    expect(pending.awaitingApproval).toBe(true);
    expect(pending.approvalId).toBe('appr-42');
    expect(service.hasPendingApproval()).toBe(true);
    expect(service.sendMessage('another question')).toBeNull();
    expect(service.error()).toContain('Approve or Reject');

    service.submitApprovalDecision(pending.id, true)?.subscribe();
    const req = httpMock.expectOne(`${environment.aiApiBaseUrl}/approvals/decision`);
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({
      conversation_id: 'conv-hitl',
      approval_id: 'appr-42',
      approved: true,
      reviewer_note: undefined,
    });
    req.flush({
      conversation_id: 'conv-hitl',
      approval_id: 'appr-42',
      approved: true,
      status: 'approved_simulated',
      assistant_message: '[SIMULATED] Action approved. No live store data was changed.',
      simulated: true,
    });

    const messages = service.messages();
    expect(messages[1].awaitingApproval).toBe(false);
    expect(messages[1].approvalDecision).toBe('approved');
    expect(messages[2].content).toContain('[SIMULATED]');
    expect(service.hasPendingApproval()).toBe(false);
  });
});
