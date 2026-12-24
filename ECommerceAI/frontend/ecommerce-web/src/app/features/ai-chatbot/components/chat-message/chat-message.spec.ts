import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ChatMessage } from '../../models/chat-message.model';
import { AiChatService } from '../../services/ai-chat.service';
import { ChatMessageComponent, toPlainExcerpt } from './chat-message';

describe('toPlainExcerpt', () => {
  it('removes heading marks but keeps C# and #1 as they are', () => {
    // Step 1: a stored excerpt with heading marks and a few look-alikes
    const raw = '# Shipping FAQ ## Do you offer free shipping? Free shipping may apply. C# and #1 stay.';

    // Step 2: heading marks are gone, the other text is unchanged
    expect(toPlainExcerpt(raw)).toBe('Shipping FAQ Do you offer free shipping? Free shipping may apply. C# and #1 stay.');
  });

  it('collapses line breaks and extra spaces', () => {
    // Step 1: the excerpt has line breaks and repeated spaces
    const raw = '## Returns\n\nYou can return items   within 30 days.';

    // Step 2: one line with single spaces
    expect(toPlainExcerpt(raw)).toBe('Returns You can return items within 30 days.');
  });
});

describe('ChatMessageComponent (FAQ answers)', () => {
  let fixture: ComponentFixture<ChatMessageComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ChatMessageComponent],
      providers: [
        {
          provide: AiChatService,
          useValue: {
            submitFeedback: () => null,
            submitApprovalDecision: () => null,
          },
        },
      ],
    }).compileComponents();

    fixture = TestBed.createComponent(ChatMessageComponent);
  });

  function show(message: ChatMessage): string {
    fixture.componentRef.setInput('message', message);
    fixture.detectChanges();
    return fixture.nativeElement.textContent as string;
  }

  it('shows the answer, the source file name and the excerpt', () => {
    // Step 1: a found FAQ answer with one source
    const text = show({
      id: '1',
      role: 'assistant',
      content: 'Standard shipping takes 3 to 5 business days inside the country.',
      timestamp: new Date(),
      status: 'sent',
      mode: 'faq',
      found: true,
      sources: [
        {
          source: 'shipping-faq.md',
          source_path: 'faq/shipping-faq.md',
          document_type: 'faq',
          chunk_index: 0,
          score: 0.74,
          excerpt: 'Standard shipping takes 3 to 5 business days inside the country.',
        },
      ],
    });

    // Step 2: the label, the answer, and the source are all on screen
    expect(text).toContain('From the FAQ');
    expect(text).toContain('Standard shipping takes 3 to 5 business days inside the country.');
    expect(text).toContain('Sources (1)');
    expect(text).toContain('shipping-faq.md');
    expect(text).toContain('faq/shipping-faq.md');
    expect(text).toContain('match 0.74');
  });

  it('shows the not-found label and no sources when the FAQ does not answer', () => {
    // Step 1: a not-found FAQ answer (sources are empty)
    const text = show({
      id: '2',
      role: 'assistant',
      content: 'I could not find this in our FAQ documents. Please contact support for help.',
      timestamp: new Date(),
      status: 'sent',
      mode: 'faq',
      found: false,
      sources: [],
    });

    // Step 2: the no-information state is clear, and there is no source list
    expect(text).toContain('Not in the FAQ documents');
    expect(text).not.toContain('Sources (');
    expect(text).not.toContain('From the FAQ');
  });

  it('shows thumbs when a LangSmith run id is present', () => {
    const text = show({
      id: 'thumbs-1',
      role: 'assistant',
      content: 'Hello!',
      timestamp: new Date(),
      status: 'sent',
      mode: 'general',
      langsmithRunId: 'run-abc',
    });

    expect(text).toContain('Was this helpful?');
  });

  it('hides thumbs after feedback is recorded', () => {
    const text = show({
      id: 'thumbs-2',
      role: 'assistant',
      content: 'Hello!',
      timestamp: new Date(),
      status: 'sent',
      mode: 'general',
      langsmithRunId: 'run-abc',
      feedbackRating: 'up',
    });

    expect(text).not.toContain('Was this helpful?');
    expect(text).toContain('Thanks for the feedback');
  });

  it('does not add FAQ labels to general chat replies', () => {
    const text = show({
      id: '3',
      role: 'assistant',
      content: 'Hello! How can I help?',
      timestamp: new Date(),
      status: 'sent',
    });

    expect(text).toContain('Hello! How can I help?');
    expect(text).not.toContain('From the FAQ');
    expect(text).not.toContain('Not in the FAQ documents');
  });

  it('shows optional timing and tokens when metrics are present', () => {
    const text = show({
      id: 'metrics-1',
      role: 'assistant',
      content: 'Hello!',
      timestamp: new Date(),
      status: 'sent',
      responseTime: 1.25,
      metrics: {
        route: 'general',
        tokens_complete: true,
        tokens: { prompt: 10, completion: 5, total: 15, source: 'ollama' },
        model_calls: 1,
        stages_ms: { general_generate: 900.4, route: 1.2 },
        calls: [{ role: 'chat', model: 'llama3.2:3b', duration_ms: 900.4 }],
        rag: {
          retrieval_strategy: 'hybrid',
          chunks_selected: 2,
          citation_status: 'kept',
          embedding_model: 'nomic-embed-text',
        },
      },
    });

    expect(text).toContain('1.25s');
    expect(text).toContain('Timing & tokens');
    expect(text).toContain('Route: general');
    expect(text).toContain('Tokens: 10 prompt');
    expect(text).toContain('general_generate');
    expect(text).toContain('Roles:');
    expect(text).toContain('chat (llama3.2:3b)');
    expect(text).toContain('RAG: hybrid');
    expect(text).toContain('2 chunk(s)');
    expect(text).not.toContain('nomic-embed-text shipping FAQ body');
  });

  it('hides timing details when metrics are absent', () => {
    const text = show({
      id: 'metrics-2',
      role: 'assistant',
      content: 'Hello!',
      timestamp: new Date(),
      status: 'sent',
    });

    expect(text).not.toContain('Timing & tokens');
  });

  it('shows Approve and Reject when awaiting approval', () => {
    const text = show({
      id: 'hitl-1',
      role: 'assistant',
      content: 'Human approval is required before this consequential action can continue.',
      timestamp: new Date(),
      status: 'sent',
      awaitingApproval: true,
      approvalId: 'appr-1',
      approvalSummary: 'Requested action: cancel_order | Order: 42',
      approvalActionType: 'cancel_order',
      approvalOrderId: '42',
    });

    expect(text).toContain('Approval required');
    expect(text).toContain('Approve');
    expect(text).toContain('Reject');
    expect(text).toContain('cancel_order');
    expect(text).not.toContain('Was this helpful?');
  });

  it('hides Approve/Reject after a decision is recorded', () => {
    const text = show({
      id: 'hitl-2',
      role: 'assistant',
      content: 'Human approval is required.',
      timestamp: new Date(),
      status: 'sent',
      awaitingApproval: false,
      approvalId: 'appr-1',
      approvalDecision: 'approved',
    });

    expect(text).not.toContain('Approval required');
    expect(text).toContain('Decision recorded: Approved (simulated)');
  });
});
