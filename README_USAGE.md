# SPTA Agent Runtime 使用指南

## 项目结构

```
ananxw_agentic/
├── main.py                 # FastAPI 服务入口
├── spta_agent.py           # SPTA Agent 实现
├── spta_runner.py          # SPTA Runner 实现
├── hw.py                   # 测试代码
├── requirements.txt         # Python 依赖
├── start.bat               # Windows 启动脚本
├── start.sh                # Linux/Mac 启动脚本
├── README_USAGE.md         # 本使用指南
├── PROJECT_FILES.md        # 项目文件清单
│
├── ui_lab-src/             # React UI 源代码
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── tsconfig.node.json
│   ├── index.html
│   └── src/
│       ├── main.tsx        # 入口文件
│       ├── index.css       # 全局样式
│       ├── App.tsx         # 主应用组件
│       └── types/
│           └── index.ts    # 类型定义
│
└── ui_lab/                 # 构建后的 UI 文件
    ├── index.html
    └── assets/
        ├── index-BANGm381.css
        └── index-3M6tPblL.js
```

## 快速开始

### 1. 安装依赖

#### Python 依赖

```bash
pip install -r requirements.txt
```

#### Node.js 依赖

```bash
cd ui_lab-src
npm install
```

### 2. 构建 UI

```bash
cd ui_lab-src
npm run build
```

构建后的文件将输出到 `ui_lab` 目录。

### 3. 启动服务

```bash
python main.py --host 0.0.0.0 --port 8090
```

### 4. 访问应用

打开浏览器访问：http://localhost:8090

## API 接口

### POST /process

处理用户消息的 SSE 流式接口。

**请求格式:**

```json
{
  "input": [
    {
      "role": "user",
      "content": [
        {
          "type": "text",
          "text": "你好"
        }
      ]
    }
  ],
  "session_id": "session_123",
  "user_id": "user_456"
}
```

**响应格式:** SSE (Server-Sent Events)

```
data: {"role": "assistant", "content": "你好！有什么可以帮助你的？"}
```

### GET /health

健康检查接口。

**响应:**

```json
{
  "status": "healthy",
  "mode": "daemon_thread",
  "runner": "ready"
}
```

## 功能特性

### ✅ 已实现

- 基于 AgentScope Runtime 的 FastAPI 服务
- SPTA (Sensing-Perceiving-Thinking-Acting) 状态机
- React 对话界面
- SSE 流式响应
- 会话管理（基于 session_id）
- 工具调用支持（Python 代码执行、Shell 命令）
- 内存管理（InMemoryMemory）

### 🎯 UI 功能

- 实时对话界面
- 消息历史记录
- 会话管理（新建、清除）
- 响应式布局
- 加载状态提示

## 配置说明

### main.py 参数

- `--host`: 服务主机地址（默认：0.0.0.0）
- `--port`: 服务端口（默认：8090）
- `--log-level`: 日志级别（DEBUG/INFO/WARNING/ERROR）

### 环境变量

- `DASHSCOPE_API_KEY`: 阿里云 DashScope API 密钥（如使用）

## 开发模式

### 前端开发

```bash
cd ui_lab-src
npm run dev
```

访问 http://localhost:5173（开发模式会自动代理到后端）

### 后端开发

```bash
python main.py --log-level DEBUG
```

## 会话管理

系统使用 `session_id` 来维护对话上下文：

- 每个会话有独立的 Agent 实例
- 会话状态保存在内存中
- 会话 ID 自动生成并保存在 localStorage
- 可以手动创建新会话或清除历史

## 工具扩展

在 `main.py` 的 `query_func` 中可以注册更多工具：

```python
toolkit = Toolkit()
toolkit.register_tool_function(execute_python_code)
toolkit.register_tool_function(execute_shell_command)
# 添加自定义工具
# toolkit.register_tool_function(your_custom_tool)
```

## 故障排除

### 服务启动失败

1. 检查端口是否被占用
2. 确认 Python 依赖已安装
3. 查看日志输出

### UI 无法连接

1. 确认后端服务已启动
2. 检查浏览器控制台错误
3. 验证 API 地址配置

### 模型调用失败

1. 检查 API Key 配置
2. 确认网络连接正常
3. 查看模型服务状态

## 性能优化建议

1. 使用 Redis 或其他持久化存储保存会话状态
2. 配置会话超时自动清理
3. 使用负载均衡支持多实例部署
4. 启用日志轮转和监控

## 安全建议

1. 添加认证机制
2. 限制请求频率
3. 过滤敏感信息
4. 使用 HTTPS 加密传输

## 更多资源

- [AgentScope 文档](https://doc.agentscope.io/)
- [AgentScope Runtime 文档](https://runtime.agentscope.io/)
- [React 文档](https://react.dev/)
- [FastAPI 文档](https://fastapi.tiangolo.com/)
