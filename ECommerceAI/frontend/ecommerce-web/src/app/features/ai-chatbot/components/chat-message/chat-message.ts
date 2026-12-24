import { DatePipe, DecimalPipe } from '@angular/common';
import { Component, inject, input } from '@angular/core';
import {
  Bot,
  BookOpen,
  Check,
  CircleAlert,
  LucideAngularModule,
  ShieldAlert,
  ThumbsDown,
  ThumbsUp,
  UserRound,
  X,
} from 'lucide-angular';
import { ChatMessage } from '../../models/chat-message.model';
import { ChatMetrics, FeedbackRating } from '../../models/chat-response.model';
import { AiChatService } from '../../services/ai-chat.service';

/**
 * Removes Markdown heading marks (# to ######) from an excerpt for display.
 * Only marks at the start of the text or after a space are removed, so "C#"
 * and "#1" stay as they are. The stored text is not changed.
 */
export function toPlainExcerpt(text: string): string {
  return text
    .replace(/(^|\s)#{1,6}(?=\s|$)/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

@Component({
  selector: 'app-chat-message',
  standalone: true,
  imports: [DatePipe, DecimalPipe, LucideAngularModule],
  templateUrl: './chat-message.html',
})
export class ChatMessageComponent {
  private readonly chat = inject(AiChatService);

  readonly message = input.required<ChatMessage>();

  protected readonly icons = {
    Bot,
    BookOpen,
    Check,
    CircleAlert,
    ShieldAlert,
    ThumbsDown,
    ThumbsUp,
    UserRound,
    X,
  };

  protected readonly plainExcerpt = toPlainExcerpt;

  protected canRate(): boolean {
    const msg = this.message();
    return (
      msg.role === 'assistant' &&
      !!msg.langsmithRunId &&
      !msg.feedbackRating &&
      !msg.awaitingApproval &&
      msg.status === 'sent'
    );
  }

  protected canDecideApproval(): boolean {
    const msg = this.message();
    return (
      msg.role === 'assistant' &&
      msg.awaitingApproval === true &&
      !!msg.approvalId &&
      !msg.approvalDecision &&
      msg.status === 'sent'
    );
  }

  protected hasMetrics(): boolean {
    const msg = this.message();
    return msg.role === 'assistant' && !!msg.metrics;
  }

  protected stageEntries(metrics: ChatMetrics | undefined): { name: string; ms: number }[] {
    const stages = metrics?.stages_ms ?? {};
    return Object.keys(stages)
      .sort()
      .map((name) => ({ name, ms: Number(stages[name]) }));
  }

  protected onRate(rating: FeedbackRating): void {
    const request$ = this.chat.submitFeedback(this.message().id, rating);
    request$?.subscribe({ error: () => undefined });
  }

  protected onApproval(approved: boolean): void {
    const request$ = this.chat.submitApprovalDecision(this.message().id, approved);
    request$?.subscribe({ error: () => undefined });
  }
}
