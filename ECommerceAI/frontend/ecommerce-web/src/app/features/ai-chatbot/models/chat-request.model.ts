import { ChatHistoryMessage } from './chat-message.model';

export interface ChatRequest {
  message: string;
  conversation_id?: string | null;
  conversation_history?: ChatHistoryMessage[] | null;
}
