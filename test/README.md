# 测试目录

LCM Context Engine 测试套件 - 核心集成测试与功能验证

## 目录结构

```
test/
├── __init__.py                          # 包初始化
├── README.md                            # 测试说明文档
│
├── test_context_core_integration.py     # ⭐ 核心集成测试（4 个主要场景）
├── test_context_leaf.py                 # Leaf 节点功能综合测试
├── test_context_compaction.py           # 压缩策略测试
├── test_context_condensed_metadata.py   # 浓缩节点 metadata 测试
├── test_context_summarizer.py           # 摘要器测试
├── test_context_active_context.py       # Active Context 测试
├── test_context_external_leaf.py        # 外部 Leaf 模式测试
│
└── ... (其他历史测试脚本，逐步废弃)
```

## 运行测试

### 从项目根目录运行

```bash
# 运行核心集成测试（推荐）
python -c "import sys; sys.path.insert(0, '.'); exec(open('test/test_context_core_integration.py').read())"

# 运行单个功能测试
python -c "import sys; sys.path.insert(0, '.'); exec(open('test/test_context_leaf.py').read())"
python -c "import sys; sys.path.insert(0, '.'); exec(open('test/test_context_condensed_metadata.py').read())"

# 使用 pytest 运行（需要 pytest-asyncio 插件）
pytest test_context_core_integration.py -v
pytest test_context_compaction.py -v
```

### 直接运行测试文件

```bash
cd test

# 运行核心集成测试
python -c "import sys; sys.path.insert(0, '..'); exec(open('test_context_core_integration.py').read())"

# 运行单个测试
python -c "import sys; sys.path.insert(0, '..'); exec(open('test_context_leaf.py').read())"
python -c "import sys; sys.path.insert(0, '..'); exec(open('test_context_compaction.py').read())"
```

## 核心测试用例

### test_context_core_integration.py - 核心集成测试

测试 4 个主要场景，覆盖 LCM 引擎的核心功能：

#### 场景 1: 内部模式 - 消息写入 → Leaf 创建 → 摘要生成
- 添加消息（超过阈值自动创建 Leaf）
- 触发压缩生成摘要
- **验证**：ActiveContext 消息数量、数据库 Leaf 节点、Memory 与 DB 同步

#### 场景 2: 外部模式 - Leaf 占位 → 消息写入 → 占位符更新摘要
- 添加消息
- 外部创建 Leaf 占位符
- 生成摘要（更新占位符）
- **验证**：ActiveContext 内容、数据库 Leaf 及摘要、Thing ID 正确性

#### 场景 3: 浓缩场景 - Leaf 摘要 → 继续添加消息 → 浓缩节点生成
- 创建多个 Leaf 并生成摘要
- 继续添加消息
- 触发浓缩（多个 Leaf → Condensed 节点）
- **验证**：ActiveContext 压缩效果、数据库 Condensed 节点、层级关系

#### 场景 4: 完整集成 - LLM 摘要器 + Leaf + 浓缩全流程
- 配置引擎（使用 SimpleSummarizer）
- 添加大量消息
- 自动创建 Leaf 并生成摘要
- 触发浓缩
- **验证**：完整流程、压缩率、Memory 与 DB 一致性

每个测试都包含：
- ✅ ActiveContext 返回验证（消息数量变化）
- ✅ 数据库验证（Leaf 及摘要增加）
- ✅ Memory 与 DB 同步验证

## 独立功能测试

### test_context_leaf.py - Leaf 节点功能综合测试

测试 Leaf 节点的完整功能及 Metadata 验证：

**测试用例**：
1. **内部模式** - 自动检测、自动分组、自动摘要
   - ActiveContext 验证（消息数量、摘要层级）
   - 数据库验证（Leaf 节点数、metadata）
2. **外部模式** - 手动创建、手动触发、外部控制
   - ActiveContext 验证
   - 数据库验证（Thing ID、metadata）
3. **占位符强校验** - 空 ID、None、不存在 ID 的处理
   - 5 个校验场景验证
4. **Metadata 边界值** - covered_message_ids、memo
   - 少量消息（5 条）- 记录所有 ID
   - 边界值（64 条）- 记录所有 ID
   - 大量消息（100 条）- covered_message_ids 为 NULL，memo 有备注

**说明**：
- 每个测试都同时验证 ActiveContext 和数据库
- Metadata 包含：covered_message_count、covered_message_ids、memo、span 范围

### test_context_compaction.py - 压缩策略测试

测试压缩和浓缩的完整策略：

**测试用例**：
1. **Policy 阈值判断** - Soft/Hard threshold 验证
2. **压缩触发逻辑** - 手动/自动触发压缩
3. **浓缩顺序验证** - 从最旧叶子节点开始浓缩
4. **任务锁机制** - 防止并发压缩

**说明**：
- 每个测试都验证数据库统计和节点状态
- 浓缩顺序验证确保 FIFO（先进先出）策略

### test_context_condensed_metadata.py - 浓缩节点 Metadata 测试

测试浓缩节点的 metadata 内容：

**测试用例**：
1. **基础 metadata** - 18 条消息，6 个 Leaf，触发浓缩
2. **大量 Leaf** - 40 条消息，20 个 Leaf，多次浓缩

**验证内容**：
- `message_ids` - 浓缩的子节点 ID 列表
- `summary_level` - 浓缩层级（2, 3, ...）
- `covered_leaf_count` - 覆盖的叶子节点数量
- `span` 信息 - 浓缩范围

### test_placeholder_validation.py - 占位符校验测试

测试 `addLeafPlaceholder` 的强校验逻辑：

**测试用例**：
1. ✅ message_ids 为空 → 抛出 ValueError
2. ✅ message_ids 为 None → 抛出 ValueError
3. ✅ message_ids 中存在不存在的 ID → 打印日志并剔除
4. ✅ message_ids 都存在于数据库 → 成功创建
5. ✅ 所有 message_ids 都不存在 → 抛出 ValueError

### test_context_summarizer.py - 摘要器测试

测试不同的摘要器实现及对比：

**测试用例**：
1. **SimpleSummarizer** - 简单拼接摘要（外部模式）
2. **LLMSummarizer** - LLM 生成摘要（需要 Ollama qwen3.5:9b）
3. **对比测试** - Simple vs LLM 摘要质量对比
   - 长度对比
   - 质量对比（优缺点分析）
   - 适用场景对比
4. **外部模式** - 占位符摘要生成（`generateLeafSummary` 方法）

**说明**：
- LLM 测试需要本地运行 Ollama 服务
- 对比测试展示了两种摘要器的差异

### test_context_external_leaf.py - 外部 Leaf 模式测试

测试外部模式下的 Leaf 节点功能：

- **内部模式**：自动检测、自动分组、自动摘要
- **外部模式**：手动创建、手动触发、外部控制
- **模式互斥**：验证内部模式不允许外部调用

## 数据库路径

测试使用的数据库路径配置：

1. **默认路径**：`./lcm_workspace/lossless_store.db`（相对于当前工作目录）
2. **环境变量**：可通过 `LCM_DB_PATH` 自定义数据库路径
3. **入口脚本**：`run_tests.py` 自动设置数据库路径为项目根目录

## 测试说明

### 核心测试验证点

每个核心测试场景都验证以下内容：

1. **ActiveContext 构建**
   - 消息总数
   - 原始消息数
   - 摘要层级分布
   - 压缩率

2. **数据库状态**
   - 总消息数
   - Leaf 节点数
   - Condensed 节点数
   - 类型分布

3. **Memory 与 DB 同步**
   - 记录数一致
   - 关键字段匹配（summary_id, summary_parent_id, thing_id, type_mark）
   - metadata 一致性

### 测试前置条件

- 测试会清空数据库，请勿在生产环境运行
- 确保在项目根目录运行 `run_tests.py` 以保证相对路径正确
- 某些测试可能需要网络连接（如 LLM 摘要）

### 调试建议

1. **查看日志**：某些测试需要详细日志，可以添加 `logging.basicConfig(level=logging.DEBUG)`
2. **单步调试**：先运行单个测试场景，确认通过后再运行完整套件
3. **数据库检查**：测试失败时，检查 `lcm_workspace/lossless_store.db` 的内容

## 测试架构演进

### 第一阶段（当前）
- ✅ 核心集成测试框架
- ✅ 独立功能测试脚本
- ✅ 占位符校验测试
- ✅ Metadata 验证测试

### 第二阶段（计划）
- [ ] 性能测试（大量消息、高并发）
- [ ] 边界条件测试（token 预算极限）
- [ ] 异常场景测试（数据库错误、网络错误）
- [ ] 回归测试套件

## 废弃的历史测试脚本（可以删除）

以下脚本的功能已合并到核心测试中，**可以安全删除**：

### 完全重复的脚本（8 个）

| 脚本 | 合并到 | 说明 |
|------|--------|------|
| `test_context_external_leaf.py` | `test_context_core_integration.py` | 场景 2 已覆盖外部 Leaf 模式 |
| `test_compaction_debug.py` | `test_context_core_integration.py` | 场景 3、4 已覆盖压缩流程 |
| `test_condensation_order.py` | `test_context_core_integration.py` | 场景 3 已覆盖浓缩逻辑 |
| `test_debug_compact.py` | `test_context_core_integration.py` | 压缩调试已整合 |
| `test_debug_memory.py` | `test_context_core_integration.py` | Memory 调试已整合 |
| `test_debug_memory2.py` | `test_context_core_integration.py` | Memory 调试已整合 |
| `test_summarizer.py` | `test_context_summarizer.py` | 摘要器功能重复 |
| `test_summarizer_comparison.py` | `test_context_summarizer.py` | 摘要器比较已整合 |

### 临时调试脚本（4 个）

| 脚本 | 合并到 | 说明 |
|------|--------|------|
| `test_llm_quick.py` | `test_context_summarizer.py` | 快速测试已整合 |
| `test_get_active_context.py` | `test_context_core_integration.py` | ActiveContext 获取已覆盖 |
| `test_context_management.py` | `test_context_core_integration.py` | 上下文管理已整合 |
| `test_lcm_inmemory_window.py` | `test_context_core_integration.py` | 窗口缓存已整合 |

### 已删除的脚本

#### 摘要器测试（已合并为 1 个）

- ~~`test_summarizer.py`~~ - **已删除**：功能已整合到新的 `test_context_summarizer.py`
- ~~`test_llm_summarizer.py`~~ - **已删除**：合并到 `test_context_summarizer.py`
- ~~`test_llm_quick.py`~~ - **已删除**：合并到 `test_context_summarizer.py`
- ~~`test_summarizer_comparison.py`~~ - **已删除**：对比功能已整合到 `test_context_summarizer.py`

#### 其他重复脚本（已删除）

- ~~`test_window_cache.py`~~ - **已删除**：基于消息条数控制的功能应该移除，改用 Token 预算控制
- ~~`test_active_context_external_leaf.py`~~ - **已删除**：合并到核心测试
- ~~`test_compaction_debug.py`~~ - **已删除**：合并到核心测试
- ~~`test_condensation_order.py`~~ - **已删除**：合并到核心测试
- ~~`test_debug_*.py`~~ - **已删除**：调试脚本已整合
  - `test_debug_compact.py` - 压缩调试
  - `test_debug_memory.py` - Memory 调试
  - `test_debug_memory2.py` - Memory 调试
- ~~`test_get_active_context.py`~~ - **已删除**：功能已整合到核心测试
- ~~`test_context_management.py`~~ - **已删除**：使用旧 API，功能已整合
- ~~`test_lcm_inmemory_window.py`~~ - **已删除**：窗口缓存测试已删除

### 已移除的功能（主体代码）

#### context_engine.py 和 context_policy.py

**移除的参数**（基于消息条数的硬限制控制）：
- ❌ `max_raw_messages` - 最大原始消息数限制
- ❌ `min_raw_messages` - 最小原始消息数限制

**保留的参数**（重要的保护机制）：
- ✅ `protected_raw_messages` - 保护的最近原始消息数（默认 8 条）
- ✅ `budget` - Token 预算控制（主要控制方式）

**清理逻辑**：
- ✅ `cleanup()` - 不再支持 `max_raw_messages` 参数，完全基于 Token 预算自动清理

#### Leaf 节点测试（已合并为 1 个）

- ~~`test_leaf_metadata.py`~~ - **已删除**：合并到 `test_context_leaf.py`
- ~~`test_leaf_modes.py`~~ - **已删除**：合并到 `test_context_leaf.py`
- ~~`test_placeholder_validation.py`~~ - **已删除**：合并到 `test_context_leaf.py`

#### 压缩与浓缩测试（已合并为 2 个）

- ~~`test_debug_compact.py`~~ - **已删除**：合并到 `test_context_compaction.py`
- ~~`test_context_management.py`~~ - **已删除**：使用旧 API，功能已整合
- ~~`test_condensed_metadata.py`~~ - **已删除**：优化后保留为 `test_context_condensed_metadata.py`
- ~~`test_condensation_order.py`~~ - **已删除**：合并到 `test_context_compaction.py`
- ~~`test_compaction_strategy.py`~~ - **已删除**：使用旧 API，功能已整合
- ~~`test_compaction_debug.py`~~ - **已删除**：纯调试，功能已整合

## 常见问题

### Q: 为什么测试失败？

A: 可能原因：
1. 数据库路径不正确 - 确保在项目根目录运行
2. 数据库被锁定 - 关闭其他占用数据库的程序
3. 依赖库缺失 - 运行 `pip install -r requirements.txt`
4. 功能未实现 - 某些测试可能超前于当前实现

### Q: 如何添加新测试？

A: 
1. 如果是核心场景的扩展，添加到 `test_core_integration.py`
2. 如果是独立功能，创建新的 `test_<feature>.py`
3. 更新此 README 文档

### Q: 测试运行缓慢？

A: 
1. 减少消息数量（修改测试配置）
2. 跳过 LLM 测试（需要网络）
3. 使用更小的预算配置
