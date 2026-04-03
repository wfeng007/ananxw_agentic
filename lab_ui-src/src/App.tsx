import React, { useState, useRef, useEffect } from 'react'
import { Layout, Menu, Input, Button, message as AntdMessage } from 'antd'
import { SendOutlined, UserOutlined, RobotOutlined, ClearOutlined, SettingOutlined } from '@ant-design/icons'
import type { Message } from './types'

const { Header, Sider, Content } = Layout
const { TextArea } = Input

const API_BASE_URL = window.location.origin

interface ChatMessageProps {
  message: Message
}

const ChatMessage: React.FC<ChatMessageProps> = ({ message }) => {
  const isUser = message.role === 'user'
  const isSystem = message.role === 'system'
  const isPluginCall = message.type === 'plugin_call'
  const isPluginOutput = message.type === 'plugin_call_output'

  const getBackgroundColor = () => {
    if (isUser) return '#1890ff'
    if (isSystem) return '#ff4d4f'
    if (isPluginOutput) return '#722ed1'
    if (isPluginCall) return '#fa8c16'
    return '#f0f0f0'
  }

  const getTextColor = () => {
    if (isUser || isSystem || isPluginOutput || isPluginCall) return '#fff'
    return '#000'
  }

  return (
    <div
      style={{
        display: 'flex',
        justifyContent: isUser ? 'flex-end' : 'flex-start',
        marginBottom: '16px',
      }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          maxWidth: '80%',
          flexDirection: isUser ? 'row-reverse' : 'row',
        }}
      >
        <div
          style={{
            width: '36px',
            height: '36px',
            borderRadius: '50%',
            backgroundColor: isUser ? '#1890ff' : isSystem ? '#ff4d4f' : isPluginOutput ? '#722ed1' : '#52c41a',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: '#fff',
            flexShrink: 0,
            marginLeft: isUser ? '8px' : '0',
            marginRight: isUser ? '0' : '8px',
          }}
        >
          {isUser ? <UserOutlined /> : isSystem ? <SettingOutlined /> : <RobotOutlined />}
        </div>
        <div
          style={{
            backgroundColor: getBackgroundColor(),
            color: getTextColor(),
            padding: '12px 16px',
            borderRadius: '12px',
            marginLeft: isUser ? '0' : '8px',
            marginRight: isUser ? '8px' : '0',
            wordBreak: 'break-word',
            whiteSpace: 'pre-wrap',
          }}
        >
          {message.content}
        </div>
      </div>
    </div>
  )
}

const App: React.FC = () => {
  const [messages, setMessages] = useState<Message[]>([])
  const [inputValue, setInputValue] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [sessionId, setSessionId] = useState<string>(() => {
    const saved = localStorage.getItem('spta_session_id')
    return saved || `session_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`
  })
  
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const [selectedMenu, setSelectedMenu] = useState('chat')

  useEffect(() => {
    localStorage.setItem('spta_session_id', sessionId)
  }, [sessionId])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const generateMessageId = () => `msg_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`

  const sendMessage = async (content: string) => {
    if (!content.trim() || isLoading) return

    const userMessage: Message = {
      id: generateMessageId(),
      role: 'user',
      content: content.trim(),
      timestamp: new Date(),
    }

    setMessages(prev => [...prev, userMessage])
    setInputValue('')
    setIsLoading(true)

    try {
      const requestBody = {
        input: [
          {
            role: 'user',
            content: [
              {
                type: 'text',
                text: content.trim(),
              },
            ],
          },
        ],
        session_id: sessionId,
        user_id: 'default_user',
      }

      const response = await fetch(`${API_BASE_URL}/process`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(requestBody),
      })

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }

      const reader = response.body?.getReader()
      if (!reader) {
        throw new Error('ReadableStream not supported')
      }

      const decoder = new TextDecoder()
      let buffer = ''
      let currentAssistantMessageId: string | null = null
      let accumulatedContent = ''
      let hasReceivedMessage = false  // 标记是否收到过消息
      let pluginMessageIds: Record<string, string> = {}  // 跟踪 plugin_call/output 的消息ID

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const data = JSON.parse(line.slice(6))
              
              // 提取文本内容
              let contentText = ''
              const msgType = data.type || 'message'
              
              // Content 对象：有 text 字段（delta 增量内容）
              if (data.text) {
                contentText = data.text
              }
              // Message 对象：有 content 数组（完整内容）
              else if (data.content) {
                if (typeof data.content === 'string') {
                  contentText = data.content
                } else if (Array.isArray(data.content)) {
                  // 特殊处理 plugin_call 和 plugin_call_output
                  if (msgType === 'plugin_call') {
                    contentText = data.content
                      .map((block: any) => {
                        if (block.data) {
                          const args = block.data.arguments ? JSON.parse(block.data.arguments) : {}
                          return `🔧 工具调用: ${block.data.name}\n📝 参数: ${JSON.stringify(args, null, 2)}`
                        }
                        return ''
                      })
                      .filter((t: string) => t)
                      .join('\n\n')
                  } else if (msgType === 'plugin_call_output') {
                    contentText = data.content
                      .map((block: any) => {
                        if (block.data) {
                          let output = block.data.output
                          try {
                            const parsed = JSON.parse(output)
                            const textContent = parsed.find((p: any) => p.type === 'text')
                            if (textContent && textContent.text) {
                              const textStr = textContent.text
                              const returncodeMatch = textStr.match(/<returncode>(\d+)<\/returncode>/)
                              const stdoutMatch = textStr.match(/<stdout>(.*?)<\/stdout>/s)
                              const stderrMatch = textStr.match(/<stderr>(.*?)<\/stderr>/s)
                              
                              const returncode = returncodeMatch ? returncodeMatch[1] : undefined
                              const stdout = stdoutMatch ? stdoutMatch[1].replace(/\\r\\n/g, '\n').replace(/\\n/g, '\n') : ''
                              const stderr = stderrMatch ? stderrMatch[1].replace(/\\r\\n/g, '\n').replace(/\\n/g, '\n') : ''
                              
                              return `📤 工具输出 (${block.data.name}):\n${returncode !== undefined ? `返回码: ${returncode}` : ''}${stdout ? `\n标准输出:\n${stdout}` : ''}${stderr ? `\n标准错误:\n${stderr}` : ''}`
                            }
                          } catch {
                            return `📤 工具输出 (${block.data.name}):\n${output}`
                          }
                        }
                        return ''
                      })
                      .filter((t: string) => t)
                      .join('\n\n')
                  } else {
                    // 普通消息
                    contentText = data.content
                      .filter((block: any) => block.type === 'text')
                      .map((block: any) => block.text)
                      .join('')
                  }
                }
              }

              // 判断类型
              // object="message" + status="in_progress"/"created" → 创建新消息框
              const isNewMessageStart = data.object === 'message' && (data.status === 'in_progress' || data.status === 'created')
              // object="message" + status="completed" → 结束消息框
              const isMessageCompleted = data.object === 'message' && data.status === 'completed'
              // object="content" + status="completed" → 内容完成
              const isContentCompleted = data.object === 'content' && data.status === 'completed'
              
              // 打印非 content 类型的日志
              if (data.object !== 'content') {
                console.log('[SSE]', JSON.stringify(data))
              }
              
              // 判断是否是 plugin_call 或 plugin_call_output
              const isPluginMessage = msgType === 'plugin_call' || msgType === 'plugin_call_output'
              
              // 处理 plugin_call 和 plugin_call_output - 根据 data.id 跟踪消息框
              if (isPluginMessage && data.id) {
                const backendMsgId = data.id
                const existingMsgId = pluginMessageIds[backendMsgId]
                
                let role: 'assistant' | 'tool' = 'assistant'
                if (msgType === 'plugin_call_output') {
                  role = 'tool'
                }
                
                if (existingMsgId) {
                  // 已存在，更新消息内容
                  setMessages(prev =>
                    prev.map(msg =>
                      msg.id === existingMsgId
                        ? { ...msg, content: contentText }
                        : msg
                    )
                  )
                } else {
                  // 不存在，创建新消息框并跟踪
                  const newMsgId = generateMessageId()
                  pluginMessageIds[backendMsgId] = newMsgId
                  const newMessage: Message = {
                    id: newMsgId,
                    role: role,
                    content: contentText,
                    timestamp: new Date(),
                    type: msgType as 'message' | 'plugin_call' | 'plugin_call_output',
                  }
                  setMessages(prev => [...prev, newMessage])
                }
                hasReceivedMessage = true
                continue
              }
              
              // 普通消息处理 - 原有逻辑
              
              // 处理消息框开始 - 创建新消息框
              if (isNewMessageStart) {
                // 创建新消息框
                currentAssistantMessageId = generateMessageId()
                accumulatedContent = ''
                hasReceivedMessage = false
                
                let role: 'assistant' | 'tool' = 'assistant'
                if (msgType === 'plugin_call_output') {
                  role = 'tool'
                }
                
                const newMessage: Message = {
                  id: currentAssistantMessageId,
                  role: role,
                  content: '',
                  timestamp: new Date(),
                  type: msgType as 'message' | 'plugin_call' | 'plugin_call_output',
                }
                setMessages(prev => [...prev, newMessage])
                continue
              }
              
              // 处理消息框结束 - 消息完成
              if (isMessageCompleted) {
                // 如果有内容需要显示，创建消息框
                if (contentText && !currentAssistantMessageId) {
                  currentAssistantMessageId = generateMessageId()
                  let role: 'assistant' | 'tool' = 'assistant'
                  if (msgType === 'plugin_call_output') {
                    role = 'tool'
                  }
                  const newMessage: Message = {
                    id: currentAssistantMessageId,
                    role: role,
                    content: contentText,
                    timestamp: new Date(),
                    type: msgType as 'message' | 'plugin_call' | 'plugin_call_output',
                  }
                  setMessages(prev => [...prev, newMessage])
                }
                // 标记消息已接收
                hasReceivedMessage = true
                currentAssistantMessageId = null
                accumulatedContent = ''
                continue
              }
              
              if (contentText) {
                // 增量内容处理 - 更新当前消息框
                if (!currentAssistantMessageId) {
                  // 没有当前消息框，创建新消息
                  currentAssistantMessageId = generateMessageId()
                  accumulatedContent = contentText
                  hasReceivedMessage = true
                  
                  let role: 'assistant' | 'tool' = 'assistant'
                  if (msgType === 'plugin_call_output') {
                    role = 'tool'
                  }
                  
                  const newMessage: Message = {
                    id: currentAssistantMessageId,
                    role: role,
                    content: contentText,
                    timestamp: new Date(),
                    type: msgType as 'message' | 'plugin_call' | 'plugin_call_output',
                  }
                  setMessages(prev => [...prev, newMessage])
                } else {
                  // 如果是内容完成状态，直接替换整个内容
                  if (isContentCompleted) {
                    accumulatedContent = contentText
                  } else {
                    // 累加内容（delta 模式）
                    accumulatedContent += contentText
                  }
                  // 更新当前消息
                  setMessages(prev => 
                    prev.map(msg => 
                      msg.id === currentAssistantMessageId 
                        ? { ...msg, content: accumulatedContent }
                        : msg
                    )
                  )
                }
              }
            } catch (e) {
              console.warn('Failed to parse SSE data:', e)
            }
          }
        }
      }

      if (!hasReceivedMessage) {
        // 没有收到任何响应
        const errorMessage: Message = {
          id: generateMessageId(),
          role: 'system',
          content: '（无响应内容）',
          timestamp: new Date(),
        }
        setMessages(prev => [...prev, errorMessage])
      }
    } catch (error) {
      console.error('发送消息失败:', error)
      AntdMessage.error('发送消息失败，请检查服务是否正常运行')
      
      const errorMessage: Message = {
        id: generateMessageId(),
        role: 'system',
        content: `错误：${error instanceof Error ? error.message : '未知错误'}`,
        timestamp: new Date(),
      }
      setMessages(prev => [...prev, errorMessage])
    } finally {
      setIsLoading(false)
    }
  }

  const handleSend = () => {
    if (inputValue.trim()) {
      sendMessage(inputValue)
    }
  }

  const handleKeyPress = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const handleClearHistory = () => {
    setMessages([])
    AntdMessage.success('对话历史已清除')
  }

  const handleNewSession = () => {
    const newSessionId = `session_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`
    setSessionId(newSessionId)
    setMessages([])
    AntdMessage.success('已创建新会话')
  }

  const menuItems = [
    {
      key: 'chat',
      icon: <RobotOutlined />,
      label: '对话',
    },
    {
      key: 'settings',
      icon: <SettingOutlined />,
      label: '设置',
    },
  ]

  return (
    <Layout style={{ height: '100vh' }}>
      <Sider width="200px" theme="light" style={{ borderRight: '1px solid #e8e8e8' }}>
        <div style={{ padding: '16px', borderBottom: '1px solid #e8e8e8' }}>
          <h2 style={{ margin: 0, fontSize: '18px' }}>SPTA Agent</h2>
        </div>
        <Menu
          mode="inline"
          selectedKeys={[selectedMenu]}
          items={menuItems}
          onClick={({ key }) => setSelectedMenu(key)}
          style={{ borderRight: 0 }}
        />
        <div style={{ padding: '16px', borderTop: '1px solid #e8e8e8' }}>
          <Button 
            block 
            icon={<ClearOutlined />} 
            onClick={handleClearHistory}
            style={{ marginBottom: '8px' }}
          >
            清除历史
          </Button>
          <Button 
            block 
            icon={<UserOutlined />} 
            onClick={handleNewSession}
          >
            新建会话
          </Button>
        </div>
      </Sider>
      <Layout>
        <Header style={{ 
          background: '#fff', 
          padding: '0 24px',
          borderBottom: '1px solid #e8e8e8',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}>
          <span style={{ fontSize: '16px', fontWeight: 500 }}>
            {selectedMenu === 'chat' ? '智能对话' : '设置'}
          </span>
          <div style={{ fontSize: '12px', color: '#999' }}>
            Session: {sessionId.slice(-12)}
          </div>
        </Header>
        <Content style={{ 
          padding: '24px', 
          display: 'flex', 
          flexDirection: 'column',
          overflow: 'hidden',
        }}>
          {selectedMenu === 'chat' ? (
            <>
              <div style={{ 
                flex: 1, 
                overflowY: 'auto', 
                marginBottom: '24px',
                paddingRight: '8px',
              }}>
                {messages.length === 0 ? (
                  <div style={{ 
                    textAlign: 'center', 
                    color: '#999', 
                    marginTop: '100px',
                    fontSize: '16px',
                  }}>
                    <RobotOutlined style={{ fontSize: '48px', marginBottom: '16px', display: 'block' }} />
                    <div>开始与 SPTA Agent 对话吧！</div>
                    <div style={{ fontSize: '14px', marginTop: '8px' }}>
                      输入消息并按 Enter 发送，Shift+Enter 换行
                    </div>
                  </div>
                ) : (
                  messages.map(msg => (
                    <ChatMessage key={msg.id} message={msg} />
                  ))
                )}
                <div ref={messagesEndRef} />
              </div>
              
              <div style={{ position: 'relative' }}>
                <TextArea
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyPress={handleKeyPress}
                  placeholder="输入消息..."
                  autoSize={{ minRows: 2, maxRows: 6 }}
                  disabled={isLoading}
                  style={{ 
                    paddingRight: '100px',
                    resize: 'none',
                  }}
                />
                <Button
                  type="primary"
                  icon={<SendOutlined />}
                  onClick={handleSend}
                  loading={isLoading}
                  disabled={!inputValue.trim()}
                  style={{
                    position: 'absolute',
                    right: '8px',
                    bottom: '8px',
                    height: 'auto',
                    padding: '4px 16px',
                  }}
                >
                  发送
                </Button>
              </div>
            </>
          ) : (
            <div style={{ padding: '24px', background: '#fff', borderRadius: '8px' }}>
              <h3>会话设置</h3>
              <p>当前会话 ID: {sessionId}</p>
              <p>API 地址：{API_BASE_URL}/process</p>
              <p>服务状态：{isLoading ? '忙碌' : '就绪'}</p>
            </div>
          )}
        </Content>
      </Layout>
    </Layout>
  )
}

export default App
