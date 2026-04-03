# SPTA Agent Runtime - 项目文件清单

## 核心文件

### 后端服务

- **main.py** - FastAPI 服务入口，集成 SPTA Agent 和 agentscope-runtime
- **spta\_agent.py** - SPTA Agent 实现
- **spta\_runner.py** - SPTA Runner 实现
- **hw\.py** - 测试代码

### 前端源码 (ui\_lab-src/)

```
ui_lab-src/
├── package.json              # npm 依赖配置
├── vite.config.ts            # Vite 构建配置
├── tsconfig.json             # TypeScript 配置
├── tsconfig.node.json        # Node 环境 TypeScript 配置
├── index.html                # HTML 模板
└── src/
    ├── main.tsx              # React 入口文件
    ├── index.css             # 全局样式
    ├── App.tsx               # 主应用组件（对话界面）
    └── types/
        └── index.ts          # TypeScript 类型定义
```

### 前端构建 (ui\_lab/)

```
ui_lab/
├── index.html                # 入口 HTML
└── assets/
    ├── index-BANGm381.css    # 构建后的 CSS
    └── index-3M6tPblL.js     # 构建后的 JS
```

## 配置文件

- **requirements.txt** - Python 依赖列表

## 启动脚本

- **start.bat** - Windows 启动脚本
- **start.sh** - Linux/Mac 启动脚本

## 文档

- **README\_USAGE.md** - 详细使用指南
- **PROJECT\_FILES.md** - 本文件（项目文件清单）

## 文件说明

### main.py (核心)

- 使用 `AgentApp` 创建 FastAPI 应用
- 使用 `@agent_app.query` 装饰器注册查询处理器
- 实现会话管理（基于 session\_id）
- 集成 SPTA Agent，不修改原代码
- 支持 SSE 流式响应
- 生命周期管理（启动/停止清理资源）

### spta\_agent.py

- SPTA (Sensing-Perceiving-Thinking-Acting) Agent 实现
- 基于 AgentScope 的状态机实现

### spta\_runner.py

- SPTA Runner 实现
- 与 AgentScope Runtime 集成

### ui\_lab-src/src/App.tsx (核心)

- React 主应用组件
- 对话界面实现
- SSE 流式响应处理
- 会话管理功能
- Ant Design 组件集成

### ui\_lab-src/src/types/index.ts

- 定义 Message 接口
- 定义 ChatState 接口
- TypeScript 类型支持

## 快速开始

### 1. 安装依赖

```bash
# Python 依赖
pip install -r requirements.txt

# Node.js 依赖
cd ui_lab-src
npm install
```

### 2. 构建 UI

```bash
cd ui_lab-src
npm run build
```

### 3. 启动服务

```bash
# Windows
start.bat

# Linux/Mac
./start.sh

# 或手动启动
python main.py --host 0.0.0.0 --port 8090
```

### 4. 访问应用

```
http://localhost:8090
```

## 目录结构总览

```
ananxw_agentic/
├── main.py                          # ⭐ FastAPI 服务入口
├── spta_agent.py                    # ⭐ SPTA Agent 实现
├── spta_runner.py                   # ⭐ SPTA Runner 实现
├── hw.py                            # 测试代码
├── requirements.txt                  # Python 依赖
├── start.bat                        # Windows 启动脚本
├── start.sh                         # Linux/Mac 启动脚本
├── README_USAGE.md                  # 使用指南
├── PROJECT_FILES.md                 # 本文件
│
├── ui_lab-src/                      # React 源码目录
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── tsconfig.node.json
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── index.css
│       ├── App.tsx                  # ⭐ 对话界面组件
│       └── types/
│           └── index.ts
│
└── ui_lab/                          # 构建输出目录
    ├── index.html
    └── assets/
        ├── index-BANGm381.css
        └── index-3M6tPblL.js
```

## 关键依赖

### Python

- ananxw-framework>=0.3.0
- agentscope==1.0.17
- agentscope-runtime==1.1.0
- fastapi>=0.135.1
- uvicorn>=0.24.0
- pydantic>=2.0.0

### Node.js

- react ^18.2.0
- react-dom ^18.2.0
- antd ^5.12.0
- vite ^5.0.8
- typescript ^5.3.3

## 技术栈

### 后端

- **框架**: FastAPI + agentscope-runtime
- **协议**: SSE (Server-Sent Events)
- **会话**: 内存存储（可扩展）
- **Agent**: SPTA Agent（基于 AgentScope）

### 前端

- **框架**: React 18 + TypeScript
- **UI 库**: Ant Design 5
- **构建**: Vite 5
- **通信**: Fetch API + SSE

## 端口说明

- **8090**: FastAPI 服务端口（默认）
- **5173**: Vite 开发服务器端口（开发模式）

## API 端点

- **GET /** - 欢迎页面
- **GET /health** - 健康检查
- **POST /process** - 对话接口（SSE）

## 环境变量

- **DASHSCOPE\_API\_KEY**: 阿里云 DashScope API 密钥（如使用）

## 下一步

1. 构建 React UI: `cd ui_lab-src && npm run build`
2. 启动服务：`python main.py`
3. 访问：`http://localhost:8090`

## 支持

详细文档请参考：

- README\_USAGE.md - 使用指南

## 忽略的目录

以下目录在项目分析时被忽略：

- `ref_CoPaw_1p2/` - 参考代码（CoPaw 实现）
- `ref_agentscope/` - 参考代码（AgentScope 库源码）
- `ref_agentscope_runtime/` - 参考代码（AgentScope Runtime 源码）
- `lengency/` - 测试目录
- `design_analysis/` - 设计分析文档
- `summary/` - 总结文档

