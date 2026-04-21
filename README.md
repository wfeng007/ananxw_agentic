# AnanXW Agentic

一个面向个人开发者和小工作室的**自主可持续运行 Agent** 及框架。

## 🎯 项目目标

本项目旨在构建一个**自主可持续运行的 Agent 系统**，支持个人开发者和小工作室场景下的高效使用。主要特点：

- **自主运行**：Agent 能够独立完成任务，持续学习和进化
- **可持续发展**：支持长期运行，具备记忆管理和上下文压缩能力
- **灵活集成**：可整合各类经典理论实现，提供 LAB 与评估环境
- **模块化设计**：各组件可独立运行，也可集成到更大的系统中
- **技术路线**：整体暂时基于 AgentScope 实现。之后除了自身整体可运行，也可将各部分调整适配，可集成进入 QwenPaw（原 copaw）
- **早期版本**：从Ananxw jumpin（暂停中） 中分离出来，作为独立的项目维护。

## 🏗️ 整体架构

```
AnanXW Agentic
├── Agent 核心层
│   ├── SPTAAgent (覆盖扩展 ReAct-Agent 能力)
│   └── Context Engine (基于 LCM 的上下文引擎)
├── 支撑层
│   ├── LAB 环境
│   ├── 评估系统
│   └── 记忆管理
└── 基础设施层
    └── AgentScope (基础框架)
```

## 📦 核心模块

### 1. SPTAAgent（基于 ReAct 理论）

**SPTAAgent** 是对 **ReAct-Agent** 的实际有效部分的完整覆盖与增强实现。

**核心理念**：遵循 **感觉 - 知觉（思考）- 执行** 的认知过程，并强调执行后的**重入（rerun）**机制，形成 **Reflexion 循环**。

- **感觉（Sensation）**：接收环境输入与内部状态
- **知觉/思考（Perception/Thinking）**：逻辑推理与决策
- **执行（Action）**：工具调用与环境交互
- **重入（Rerun）**：执行结果反馈 → 反思 → 新一轮循环

**位置**：`spta_agent.py`

**与 ReAct 的关系**：
- ✅ 可适配标准 ReAct-Agent 接口
- ✅ 内部实现比 ReAct 更贴近认知过程
- ✅ 强调执行后的重入机制，形成 Reflexion 学习循环

**主要功能**：
- 任务规划与分解
- 工具选择与调用
- 反思与优化（通过 rerun 机制）

### 2. Context Engine（基于 LCM）

**Lossless Context Management (LCM)** - 无损上下文管理系统：

- **Leaf 节点**：消息分组与摘要
- **Condensed 节点**：多层级浓缩
- **ActiveContext**：智能上下文构建
- **Token 预算管理**：高效的上下文窗口控制

**位置**：
- `context_engine.py` - 核心引擎
- `context_memory.py` - 记忆存储（LcmPandasMemory）
- `context_policy.py` - 压缩策略
- `context_model_store.py` - 数据模型与存储

**主要特性**：
- ✅ 内部模式：自动创建 Leaf 节点并生成摘要
- ✅ 外部模式：支持外部系统创建 Leaf 占位符
- ✅ 浓缩机制：多层级浓缩（Level 2, 3, ...）
- ✅ Token 预算：软/硬阈值控制
- ✅ 数据库持久化：SQLite 存储

### 3. LAB 与评估环境

提供完整的实验和评估框架：

- **LAB 环境**：安全的实验沙箱
- **评估系统**：Agent 能力评估
- **经典理论集成**：整合各类 AI 理论实现

**位置**：
- `lab/` - LAB 环境核心代码
- `lab_ui-src/` - 实验用界面源代码（TypeScript + React + Vite）
- `evaluation/` - 评估系统
- `main.py` - LAB UI 启动入口

**LAB UI 使用说明**：
```bash
# 启动 LAB UI（实验界面）
python main.py

# 或在 Windows 下
start.bat
```

**LAB UI 源码结构**：
```
lab_ui-src/
├── src/
│   ├── types/          # TypeScript 类型定义
│   ├── App.tsx         # 主应用组件
│   ├── index.css       # 全局样式
│   └── main.tsx        # 入口文件
├── index.html          # HTML 模板
├── package.json        # 依赖配置
└── vite.config.ts      # Vite 构建配置
```

### 4. 测试体系

完整的 TDD 测试套件：

```
test/
├── run_tests.py                      # 测试入口
├── README.md                         # 测试文档
├── test_context_core_integration.py  # ⭐ 核心集成测试
├── test_context_leaf.py              # Leaf 节点测试
├── test_context_compaction.py        # 压缩策略测试
├── test_context_condensed_metadata.py# 浓缩节点测试
├── test_context_summarizer.py        # 摘要器测试
├── test_context_active_context.py    # ActiveContext 测试
└── test_context_external_leaf.py     # 外部 Leaf 测试
```

**运行测试**：
```bash
# 快速测试（不包含 LLM）
python run_tests.py fast

# 所有测试（包含 LLM）
python run_tests.py all

# 单个测试
python run_tests.py --test=test_context_leaf
```

## 🚀 快速开始

### 环境要求

- Python 3.10+
- AgentScope
- SQLite3
- （可选）Ollama - 用于 LLM 摘要

### 安装

```bash
# 克隆项目
git clone <repository-url>
cd ananxw_agentic

# 安装依赖
pip install -r requirements.txt
```

### 基本使用

#### 1. 使用 Context Engine

```python
from context_engine import LcmContextEngine
from agentscope.message import Msg as ASMsg

# 创建引擎
engine = LcmContextEngine(
    cleanup_strategy="auto",
    messages_per_leaf=5,
    condensation_threshold=3,
)

# 添加消息
for i in range(20):
    msg = ASMsg(name="user", content=f"消息 {i+1}", role="user")
    await engine.addMessage(msg)

# 获取活跃上下文
active_ctx = await engine.currentActiveContext()
print(f"上下文消息数：{len(active_ctx.messages)}")
print(f"压缩率：{active_ctx.compression_ratio:.2%}")
```

#### 2. 使用 SPTAAgent

```python
from spta_agent import SPTAAgent

# 创建 Agent
agent = SPTAAgent(
    name="assistant",
    model="qwen3.5:9b",
    tools=["search", "calculator"],
)

# 执行任务
result = await agent.run("帮我查询今天的天气并计算温度平均值")
```

## 📊 测试覆盖率

当前测试覆盖：

| 模块 | 测试文件 | 状态 |
|------|---------|------|
| 核心集成 | test_context_core_integration.py | ✅ 4/4 |
| Leaf 节点 | test_context_leaf.py | ✅ 4/4 |
| 压缩策略 | test_context_compaction.py | ✅ 4/4 |
| 浓缩节点 | test_context_condensed_metadata.py | ✅ 2/2 |
| 摘要器 | test_context_summarizer.py | ✅ 2/2 (快速模式) |
| ActiveContext | test_context_active_context.py | ✅ 2/2 |
| 外部 Leaf | test_context_external_leaf.py | ✅ 3/3 |

**总计**：✅ 21/21 测试通过

## 🔧 配置说明

### Context Engine 配置

```python
engine = LcmContextEngine(
    # 基本配置
    cleanup_strategy="auto",  # auto | manual
    messages_per_leaf=5,      # 每个 Leaf 包含的消息数
    
    # 浓缩配置
    condensation_threshold=3,  # 触发浓缩的 Leaf 数量
    
    # Token 预算
    budget=100000,             # 总 Token 预算
    soft_threshold_ratio=0.6,  # 软阈值（60%）
    hard_threshold_ratio=1.0,  # 硬阈值（100%）
    
    # 外部模式
    external_leaf_mark="EXTERNAL_LEAF",  # 外部 Leaf 标记
    
    # 模型配置
    model=None,  # Ollama 模型（可选）
)
```

### 数据库配置

默认使用 SQLite 数据库：

```python
# 数据库路径（相对路径，基于运行目录）
DEFAULT_DB_PATH = "./ananxw_context.db"
```

## 📚 技术文档

### 核心概念

1. **Leaf 节点**：消息分组的摘要节点（Level 1）
2. **Condensed 节点**：多个 Leaf 的浓缩节点（Level >= 2）
3. **ActiveContext**：当前活跃上下文的智能视图
4. **Token 预算**：上下文窗口的 Token 限制

### 架构设计

- **单一数据源**：所有节点数据由 `LcmPandasMemory` 统一管理
- **分层压缩**：Leaf → Condensed → Higher-level Condensed
- **无损压缩**：保留所有原始消息，通过摘要减少上下文大小

### API 参考

#### BaseContextEngine（抽象接口）

```python
class BaseContextEngine(ABC):
    @abstractmethod
    async def addMessage(self, message: ASMsg) -> str:
        """添加消息"""
        pass
    
    @abstractmethod
    async def addLeafPlaceholder(
        self,
        message_ids: List[str],
        thing_id: Optional[str] = None,
    ) -> str:
        """添加 Leaf 占位符"""
        pass
    
    @abstractmethod
    async def currentActiveContext(
        self,
        budget: Optional[ContextBudget] = None,
    ) -> ActiveContext:
        """获取活跃上下文"""
        pass
    
    @abstractmethod
    async def generateLeafSummary(
        self,
        summary_id: str,
        message_ids: List[str],
    ) -> str:
        """生成 Leaf 摘要"""
        pass
```

## 🔮 未来规划

### 短期目标

1. **完善 SPTAAgent**：增强 ReAct 推理能力
2. **优化 LCM**：提升压缩效率和摘要质量
3. **扩展 LAB 环境**：提供更多实验工具

### 中期目标

1. **集成经典理论**：
   - ToM（Theory of Mind）
   - IRL（Inverse Reinforcement Learning）
   - 其他认知架构

2. **评估系统**：
   - Agent 能力评估基准
   - 自动化测试框架

### 长期愿景

1. **独立运行**：完整的自主 Agent 系统
2. **模块化输出**：各组件可独立使用和集成
3. **集成 QwenPaw**：将各模块适配并集成到 QwenPaw（原 copaw）项目中

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

### 开发流程

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

### 代码规范

- 遵循 PEP 8 规范
- 使用类型注解
- 编写单元测试
- 保持代码简洁

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 📧 联系方式

- 项目地址：`d:\home\A11code_workspace\ananxw_agentic`
- 问题反馈：请通过 GitHub Issues 提交

## 🙏 致谢

- **AgentScope**：提供基础框架支持
- **Qwen 系列模型**：强大的语言模型支持
- **社区贡献者**：感谢所有贡献代码和反馈的用户

---

**AnanXW Agentic** - 让 Agent 更智能、更自主、更可持续！🚀
