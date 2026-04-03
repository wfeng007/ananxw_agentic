export interface Message {
  id: string
  role: 'user' | 'assistant' | 'system' | 'tool'
  content: string
  timestamp: Date
  type?: 'message' | 'plugin_call' | 'plugin_call_output'
}

export interface ChatState {
  messages: Message[]
  isLoading: boolean
  sessionId: string
}
