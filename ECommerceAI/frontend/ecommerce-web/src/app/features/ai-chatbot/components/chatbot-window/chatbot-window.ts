import { Component, ElementRef, effect, inject, viewChild } from '@angular/core';
import {
  Bot,
  CircleAlert,
  LucideAngularModule,
  RotateCcw,
  Sparkles,
  Trash2,
  X,
} from 'lucide-angular';
import { AiChatService } from '../../services/ai-chat.service';
import { ChatInputComponent } from '../chat-input/chat-input';
import { ChatMessageComponent } from '../chat-message/chat-message';

@Component({
  selector: 'app-chatbot-window',
  standalone: true,
  imports: [LucideAngularModule, ChatMessageComponent, ChatInputComponent],
  templateUrl: './chatbot-window.html',
})
export class ChatbotWindowComponent {
  protected readonly chat = inject(AiChatService);
  private readonly messageContainer = viewChild<ElementRef<HTMLDivElement>>('messageContainer');

  protected readonly icons = {
    Bot,
    CircleAlert,
    RotateCcw,
    Sparkles,
    Trash2,
    X,
  };

  protected readonly suggestedQuestions = [
    'What products are available?',
    'Can you help me find a laptop?',
    'How does this shopping application work?',
  ];

  protected readonly faqQuestions = [
    'How long does standard shipping take?',
    'Can I return a damaged product?',
    'How can I reset my password?',
  ];

  /** The suggestions shown in the welcome card for the current mode */
  protected suggestions(): string[] {
    return this.chat.answerMode() === 'faq' ? this.faqQuestions : this.suggestedQuestions;
  }

  protected onSetMode(mode: 'general' | 'faq'): void {
    this.chat.setAnswerMode(mode);
  }

  constructor() {
    effect(() => {
      // Trigger auto-scroll whenever messages, loading state, or error changes
      this.chat.messages();
      this.chat.isLoading();
      this.chat.error();
      this.scrollToBottom();
    });
  }

  protected onSendMessage(message: string): void {
    const request$ = this.chat.sendMessage(message);
    request$?.subscribe({ error: () => undefined });
  }

  protected onSuggestedQuestion(question: string): void {
    this.onSendMessage(question);
  }

  protected onRetry(): void {
    const request$ = this.chat.retryLastMessage();
    request$?.subscribe({ error: () => undefined });
  }

  protected onClear(): void {
    this.chat.clearConversation();
  }

  protected onClose(): void {
    this.chat.close();
  }

  private scrollToBottom(): void {
    queueMicrotask(() => {
      const el = this.messageContainer()?.nativeElement;
      if (el) {
        el.scrollTop = el.scrollHeight;
      }
    });
  }
}
