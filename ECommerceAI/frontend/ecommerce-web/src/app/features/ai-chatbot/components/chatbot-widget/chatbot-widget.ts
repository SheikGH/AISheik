import { Component, inject } from '@angular/core';
import { LucideAngularModule, MessageCircle, X } from 'lucide-angular';
import { AiChatService } from '../../services/ai-chat.service';
import { ChatbotWindowComponent } from '../chatbot-window/chatbot-window';

@Component({
  selector: 'app-chatbot-widget',
  standalone: true,
  imports: [LucideAngularModule, ChatbotWindowComponent],
  templateUrl: './chatbot-widget.html',
})
export class ChatbotWidgetComponent {
  protected readonly chat = inject(AiChatService);

  protected readonly icons = {
    MessageCircle,
    X,
  };
}
