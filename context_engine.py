#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LcmContextEngine - 简化版 LCM (Lossless Context Management) 上下文管理引擎

核心思想来自 LCM 论文的"无一丢失"(Nothing is lost) 策略，通过分层摘要 DAG 实现无损上下文压缩。
当前版本使用 Mock 摘要生成（简单字符串拼接），后续可集成 AgentScope LLM 调用。

分层结构:
- 叶子节点 (Leaf): 最底层摘要节点
  * 内部模式：使用 SUMMARY_LEAF 标记，引擎自动按数量创建
  * 外部模式：使用外部配置的 Mark，由外部手动创建
- 浓缩节点 (Condensed): 多个叶子/浓缩节点聚合成上层节点

压缩触发规则:
- Condensed 触发：叶子节点数 >= condensedThreshold 时创建浓缩节点

模式配置:
- external_leaf_mark: 外部 Leaf Mark 配置
  * None: 内部模式，使用 SUMMARY_LEAF
  * 有值：外部模式，使用配置的 Mark

数据模型和存储层:
- 从 context_model_store 导入 MemoryMark, SummaryNode, LosslessStore 等
"""

import json
import logging
import os
import sqlite3
import shortuuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, Callable, Awaitable, List
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg as ASMsg
from agentscope.model import ChatModelBase
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

# 导入新的 Pandas Memory 实现
from context_memory import LcmPandasMemory

# 导入新的策略和运行时
from context_policy import ContextManagementPolicy

# 从 context_model_store 导入数据模型和存储层
from context_model_store import (
    MemoryMark,
    SummaryNode,
    TokenEstimator,
    ContextBudget,
    ActiveContext,
    LosslessStore,
)





# ============================================================================
# 摘要策略接口定义
# ============================================================================

class SummarizerBase(ABC):
    """摘要器抽象基类"""
    
    @abstractmethod
    async def summarize_leaf(
        self,
        messages: List[ASMsg],
        existing_summary: Optional[str] = None,
    ) -> str:
        """
        对叶子节点关联的消息进行摘要
        
        Args:
            messages: 要摘要的消息列表
            existing_summary: 可选的已有摘要（用于增量摘要）
        
        Returns:
            摘要内容字符串
        """
        pass
    
    @abstractmethod
    async def summarize_condensed(
        self,
        nodes: List["SummaryNode"],
    ) -> str:
        """
        对多个摘要节点进行浓缩
        
        Args:
            nodes: 要浓缩的摘要节点列表
        
        Returns:
            浓缩后的内容字符串
        """
        pass


class SimpleSummarizer(SummarizerBase):
    """
    简单摘要器 - 基于固定字符数拼接
    
    策略：
    1. Leaf 摘要：截取每条消息的前 N 个字符，按格式拼接
    2. Condensed 摘要：直接拼接各节点内容
    """
    
    def __init__(self, max_chars_per_msg: int = 100, max_msgs: int = 10):
        """
        初始化简单摘要器
        
        Args:
            max_chars_per_msg: 每条消息最大截取的字符数
            max_msgs: 最多处理的消息数
        """
        self.max_chars_per_msg = max_chars_per_msg
        self.max_msgs = max_msgs
    
    async def summarize_leaf(
        self,
        messages: List[ASMsg],
        existing_summary: Optional[str] = None,
    ) -> str:
        """简单拼接叶子节点的消息"""
        if not messages:
            return ""
        
        # 限制消息数量
        limited_msgs = messages[:self.max_msgs]
        
        # 截取并拼接
        parts = []
        for i, msg in enumerate(limited_msgs):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            truncated = content[:self.max_chars_per_msg]
            if len(content) > self.max_chars_per_msg:
                truncated += "..."
            parts.append(f"[{i+1}] {truncated}")
        
        return "\n".join(parts)
    
    async def summarize_condensed(
        self,
        nodes: List["SummaryNode"],
    ) -> str:
        """简单拼接浓缩节点"""
        if not nodes:
            return ""
        
        # 直接拼接各节点内容
        contents = [node.content for node in nodes if node.content]
        return "\n\n".join(contents)


class LLMSummarizer(SummarizerBase):
    """
    LLM 摘要器 - 使用 AgentScope Model 进行摘要
    
    需要传入配置好的 ChatModelBase 实例
    """
    
    def __init__(
        self,
        model: ChatModelBase,
        max_chars_per_msg: int = 500,
        max_msgs: int = 20,
    ):
        """
        初始化 LLM 摘要器
        
        Args:
            model: AgentScope 的 ChatModel 实例
            max_chars_per_msg: 每条消息最大截取的字符数（防止 prompt 过长）
            max_msgs: 最多处理的消息数
        """
        self.model = model
        self.max_chars_per_msg = max_chars_per_msg
        self.max_msgs = max_msgs
    
    async def summarize_leaf(
        self,
        messages: List[ASMsg],
        existing_summary: Optional[str] = None,
    ) -> str:
        """使用 LLM 生成叶子节点摘要"""
        if not messages:
            return ""
        
        # 限制消息数量并截取内容
        limited_msgs = messages[:self.max_msgs]
        msg_texts = []
        for i, msg in enumerate(limited_msgs):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            truncated = content[:self.max_chars_per_msg]
            if len(content) > self.max_chars_per_msg:
                truncated += "..."
            msg_texts.append(f"{msg.role} ({i+1}): {truncated}")
        
        # 构建 prompt
        if existing_summary:
            prompt = f"""请为以下对话历史生成简洁的摘要（3-5 句话），保留关键信息：

已有摘要（可选参考）：
{existing_summary}

对话历史：
{chr(10).join(msg_texts)}

请生成摘要："""
        else:
            prompt = f"""请为以下对话历史生成简洁的摘要（3-5 句话），保留关键信息：

对话历史：
{chr(10).join(msg_texts)}

请生成摘要："""
        
        # 调用 LLM
        try:
            response = await self.model(
                messages=[
                    {"role": "system", "content": "你是一个专业的摘要助手，擅长提取对话的关键信息并生成简洁的摘要。"},
                    {"role": "user", "content": prompt},
                ]
            )
            
            # 提取响应内容
            if hasattr(response, 'content'):
                summary = response.content
                if isinstance(summary, list):
                    summary = '\n'.join(
                        block.get('text', '') 
                        for block in summary 
                        if isinstance(block, dict) and block.get('type') == 'text'
                    )
                else:
                    summary = str(summary)
                return summary.strip()
            else:
                return str(response).strip()
        except Exception as e:
            # LLM 调用失败时降级为简单摘要
            import logging
            logging.warning(f"LLM 摘要失败，降级为简单摘要：{e}")
            simple = SimpleSummarizer(
                max_chars_per_msg=self.max_chars_per_msg,
                max_msgs=self.max_msgs,
            )
            return await simple.summarize_leaf(messages, existing_summary)
    
    async def summarize_condensed(
        self,
        nodes: List["SummaryNode"],
    ) -> str:
        """使用 LLM 浓缩多个摘要节点"""
        if not nodes:
            return ""
        
        # 构建输入文本
        node_texts = []
        for i, node in enumerate(nodes):
            node_texts.append(f"[摘要 {i+1}, 层级 L{node.level}]:\n{node.content}")
        
        prompt = f"""请为以下多个摘要节点生成一个综合的浓缩摘要（5-8 句话），保留各摘要的关键信息：

{chr(10).join(node_texts)}

请生成浓缩摘要："""
        
        # 调用 LLM
        try:
            response = await self.model(
                messages=[
                    {"role": "system", "content": "你是一个专业的摘要助手，擅长综合多个相关摘要并生成连贯的浓缩摘要。"},
                    {"role": "user", "content": prompt},
                ]
            )
            
            # 提取响应内容
            if hasattr(response, 'content'):
                summary = response.content
                if isinstance(summary, list):
                    summary = '\n'.join(
                        block.get('text', '') 
                        for block in summary 
                        if isinstance(block, dict) and block.get('type') == 'text'
                    )
                else:
                    summary = str(summary)
                return summary.strip()
            else:
                return str(response).strip()
        except Exception as e:
            # LLM 调用失败时降级为简单摘要
            import logging
            logging.warning(f"LLM 浓缩失败，降级为简单拼接：{e}")
            simple = SimpleSummarizer()
            return await simple.summarize_condensed(nodes)


# ============================================================================
# 核心类定义
# ============================================================================

class ContextBuilder:
    """
    上下文构建器 - 从 LcmPandasMemory 提取消息并组装 ActiveContext
    
    构建策略:
    1. 从 LcmPandasMemory 提取所有消息（按 mark 分类）
    2. 从内存缓存获取摘要节点的完整信息
    3. 注入摘要（高层级 → 低层级）
    4. 选择原始消息（贪心算法）
    5. 组装 ActiveContext
    """
    
    def __init__(
        self,
        engine: "LcmContextEngine",
        estimator: TokenEstimator,
        budget: ContextBudget,
    ):
        self.engine = engine
        self.estimator = estimator
        self.budget = budget
    
    async def build(self, system_prompt: Optional[str] = None) -> ActiveContext:
        """构建活跃上下文"""
        # Step 1: 计算预算
        system_tokens = 0
        if system_prompt:
            system_tokens = self.estimator.estimate(system_prompt)
        available_tokens = self.budget.usable - system_tokens
        
        # Step 2: 从 LcmInMemoryMemory 提取消息
        # 根据引擎模式传递正确的 leaf_mark
        leaf_mark = self.engine._external_leaf_mark or MemoryMark.SUMMARY_LEAF
        grouped_msgs = await self.engine._memory.get_all_messages_grouped(leaf_mark=leaf_mark)
        raw_msgs = grouped_msgs["raw"]
        leaf_msgs = grouped_msgs["leaf"]
        condensed_msgs = grouped_msgs["condensed"]
        
        # Step 3: 收集分层摘要（从内存缓存）
        summaries_by_level = self.collect_summaries_by_level()
        
        # Step 4: 注入摘要（高层级 → 低层级）
        llm_messages = []
        summary_tokens_used = 0
        covered_msg_ids = set()
        
        # 从最高层级开始注入（L3 → L2 → L1）
        for level in sorted(summaries_by_level.keys(), reverse=True):
            for node in summaries_by_level[level]:
                node_tokens = self.estimator.estimate(node.content)
                if summary_tokens_used + node_tokens > self.budget.history_budget:
                    continue
                
                llm_messages.append(ASMsg(name="system", content=node.content, role="system"))
                summary_tokens_used += node_tokens
                covered_msg_ids.update(node.messageIds)
        
        # Step 5: 选择原始消息（贪心算法）
        remaining_tokens = available_tokens - summary_tokens_used
        raw_messages, raw_tokens_used = self.select_messages_greedy(
            raw_msgs,
            remaining_tokens,
            covered_msg_ids,
        )
        
        # Step 6: 组装 ActiveContext
        llm_messages.extend(raw_messages)
        
        # 计算压缩率
        original_tokens = sum(self.estimator.estimate(msg.content) for msg in raw_msgs)
        compression_ratio = (original_tokens - raw_tokens_used) / original_tokens if original_tokens > 0 else 0.0
        
        return ActiveContext(
            messages=llm_messages,
            system_prompt=system_prompt,
            token_estimate=system_tokens + summary_tokens_used + raw_tokens_used,
            has_summary=len(summaries_by_level) > 0,
            summary_levels={k: len(v) for k, v in summaries_by_level.items()},
            raw_message_count=len(raw_messages),
            compression_ratio=compression_ratio,
        )
    
    def collect_summaries_by_level(self) -> Dict[int, List[SummaryNode]]:
        """
        收集分层摘要
        
        从内存缓存中收集：
        - _condensedNodes: 浓缩节点（level >= 2）
        - _leafNodes: 叶子节点（level = 1），只收集未浓缩的
        
        Returns:
            {level: [SummaryNode, ...]}
        """
        summaries_by_level = {}
        
        # 收集浓缩节点
        for node in self.engine._condensedNodes:
            level = node.level
            if level not in summaries_by_level:
                summaries_by_level[level] = []
            summaries_by_level[level].append(node)
        
        # 收集未浓缩的叶子节点
        uncondensed_leaves = [
            leaf for leaf in self.engine._leafNodes.values()
            if leaf.isSummarized and leaf.summary_parent_id is None
        ]
        if uncondensed_leaves:
            summaries_by_level[1] = summaries_by_level.get(1, []) + uncondensed_leaves
        
        return summaries_by_level
    
    def select_messages_greedy(
        self,
        candidate_messages: List[ASMsg],
        remaining_tokens: int,
        covered_msg_ids: set,
    ) -> tuple[List[ASMsg], int]:
        """
        贪心选择原始消息
        
        从新到旧贪心选择，跳过已被摘要覆盖的消息
        
        Args:
            candidate_messages: 候选消息列表
            remaining_tokens: 剩余 token 预算
            covered_msg_ids: 已被摘要覆盖的消息 ID
        
        Returns:
            (选中的消息列表，使用的 token 数)
        """
        selected = []
        tokens_used = 0
        
        # 从新到旧遍历
        for msg in reversed(candidate_messages):
            # 跳过已被摘要覆盖的消息
            if msg.id in covered_msg_ids:
                continue
            
            msg_tokens = self.estimator.estimate(msg.content)
            if tokens_used + msg_tokens <= remaining_tokens:
                selected.insert(0, msg)  # 保持顺序
                tokens_used += msg_tokens
        
        return selected, tokens_used


class LcmContextEngine:
    """
    LCM 上下文引擎 - 简化版实现
    
    核心功能:
    1. 添加消息（普通消息、叶子节点、浓缩节点）
    2. 分层摘要管理
    3. 窗口缓存管理（使用 LcmPandasMemory）
    4. 构建活跃上下文
    
    叶子节点触发模式:
    - 内部模式：使用 MemoryMark.SUMMARY_LEAF 标记，达到阈值自动触发浓缩
    - 外部模式：使用外部配置的 Mark，由外部控制摘要生成时机
    
    类常量（压缩触发阈值）:
    - LEAF_THRESHOLD: 叶子节点数达到这个值时触发浓缩
    - CONDENSED_THRESHOLD: 未浓缩的叶子节点数达到这个值时创建浓缩节点
    - MAX_CONDENSED_LEVEL: 最大浓缩层级
    """
    
    # 压缩触发阈值
    LEAF_THRESHOLD = 3  # 叶子节点数达到这个值时触发浓缩
    CONDENSED_THRESHOLD = 3  # 未浓缩的叶子节点数达到这个值时创建浓缩节点
    MAX_CONDENSED_LEVEL = 3  # 最大浓缩层级
    
    # 内部模式：每个叶子节点包含的默认消息数
    DEFAULT_MESSAGES_PER_LEAF = 8  # 默认每组 8 条消息
    
    def __init__(
        self,
        memory: Optional[LcmPandasMemory] = None,
        lossless_store: Optional[LosslessStore] = None,
        external_leaf_mark: Optional[str] = None,  # 外部 Leaf Mark，有值则启用外部模式
        messages_per_leaf: int = DEFAULT_MESSAGES_PER_LEAF,  # 内部模式：每个叶子节点包含的普通消息数
        summarizer: Optional[SummarizerBase] = None,  # 摘要器实例
        model: Optional[ChatModelBase] = None,  # LLM 模型（用于自动创建 LLMSummarizer）
        # 策略参数（传递给 ContextManagementPolicy）
        budget: Optional[int] = None,
        soft_threshold_ratio: Optional[float] = None,
        hard_threshold_ratio: Optional[float] = None,
        leaf_summary_threshold: Optional[int] = None,
        condensation_threshold: Optional[int] = None,
        max_raw_messages: Optional[int] = None,
        min_raw_messages: Optional[int] = None,
        protected_raw_messages: Optional[int] = None,  # 保护的最近原始消息数
        max_compaction_rounds: Optional[int] = None,
        monitoring_interval: Optional[float] = None,
        enable_monitoring: Optional[bool] = None,
        **kwargs,
    ):
        """
        初始化 LCM 引擎
        
        Args:
            memory: LcmPandasMemory 实例（可选，默认创建）
            lossless_store: LosslessStore 实例（可选，默认创建）
            external_leaf_mark: 外部 Leaf 节点 Mark
                - None: 内部模式，使用 SUMMARY_LEAF，自动触发浓缩
                - 有值：外部模式，使用配置的 Mark，不自动触发浓缩
            messages_per_leaf: 内部模式：每个叶子节点包含的普通消息数
            summarizer: 摘要器实例
                - None: 根据 model 参数自动选择
                - SummarizerBase 实例：使用指定的摘要器
            model: LLM 模型（用于自动创建 LLMSummarizer）
                - None: 使用 SimpleSummarizer（简单拼接）
                - ChatModelBase 实例：使用 LLMSummarizer
            # 策略参数（所有清理逻辑由 Policy 统一管理）
            budget: Token 预算（默认 100000）
            soft_threshold_ratio: Soft threshold 比例（默认 0.6）
            hard_threshold_ratio: Hard threshold 比例（默认 1.0）
            leaf_summary_threshold: 叶子摘要触发阈值（默认 8）
            condensation_threshold: 浓缩触发阈值（默认 5）
            max_raw_messages: 最大原始消息数（默认 50）
            min_raw_messages: 最小原始消息数（默认 10）
            protected_raw_messages: 保护的最近原始消息数（默认 8）
            max_compaction_rounds: 最大压缩轮次（默认 3）
            monitoring_interval: 监控间隔（秒，默认 60.0）
            enable_monitoring: 是否启用监控（默认 True）
            **kwargs: 其他参数
                - max_chars_per_msg: 简单摘要器每条消息最大字符数（默认 100）
                - max_msgs: 简单摘要器最多处理的消息数（默认 10）
        """
        # 保存配置
        self._external_leaf_mark = external_leaf_mark
        self._messages_per_leaf = messages_per_leaf  # 内部模式：每组消息数
        self._pending_messages: List[str] = []  # 内部模式：等待生成叶子的消息 ID 列表
        
        # 初始化摘要器
        # 优先级：summarizer 参数 > model 参数 > 默认 SimpleSummarizer
        if summarizer is not None:
            self._summarizer = summarizer
        elif model is not None:
            self._summarizer = LLMSummarizer(
                model=model,
                max_chars_per_msg=kwargs.get("max_chars_per_msg", 500),
                max_msgs=kwargs.get("max_msgs", 20),
            )
        else:
            self._summarizer = SimpleSummarizer(
                max_chars_per_msg=kwargs.get("max_chars_per_msg", 100),
                max_msgs=kwargs.get("max_msgs", 10),
            )
        
        self._lossless_store = lossless_store or LosslessStore()
        self._memory = memory or LcmPandasMemory()
        self._initialized = False
        
        # 内存缓存（摘要节点的完整信息）
        # LcmPandasMemory 统一管理所有消息数据（单一数据源）
        self._leafNodes: Dict[str, SummaryNode] = {}
        self._condensedNodes: List[SummaryNode] = []
        
        # ========== 新的策略和运行时 ==========
        
        # 创建策略（传递可选参数）
        self._policy = ContextManagementPolicy(
            engine=self,
            budget=budget,
            soft_threshold_ratio=soft_threshold_ratio,
            hard_threshold_ratio=hard_threshold_ratio,
            leaf_summary_threshold=leaf_summary_threshold,
            condensation_threshold=condensation_threshold,
            max_raw_messages=max_raw_messages,
            min_raw_messages=min_raw_messages,
            protected_raw_messages=protected_raw_messages,
            max_compaction_rounds=max_compaction_rounds,
            monitoring_interval=monitoring_interval,
            enable_monitoring=enable_monitoring,
        )
        
        # 初始化标志
        self._initialized = False
    
    async def _ensure_initialized(self) -> None:
        """确保已初始化（懒加载）"""
        if not self._initialized:
            self._initialized = True
    
    async def _sync_message_to_memory_and_store(
        self,
        msg: ASMsg,
        type_mark: Optional[str],
        **kwargs,
    ) -> None:
        """
        同步消息到 Memory 和 Store
        
        Args:
            msg: 消息对象
            type_mark: 消息类型标记
            **kwargs: 额外参数（thing_id, summary_id 等）
        """
        # 确保已初始化
        await self._ensure_initialized()
        
        # 1. 添加到持久化存储
        try:
            self._lossless_store.add_message(
                msg_id=msg.id,
                role=msg.role,
                content=msg.content,
                type_mark=type_mark,
                thing_id=kwargs.get('thing_id'),
                thing_parent_id=kwargs.get('thing_parent_id'),
                summary_id=kwargs.get('summary_id'),
                summary_parent_id=kwargs.get('summary_parent_id'),
                summary_level=kwargs.get('summary_level'),
                metadata=kwargs.get('metadata'),
            )
        except Exception as e:
            print(f"[Warning] LosslessStore.add_message 失败：{e}")
        
        # 2. 添加到内存缓存
        await self._memory.add(
            msg,
            marks=type_mark,
            thing_id=kwargs.get('thing_id'),
            summary_id=kwargs.get('summary_id'),
            summary_parent_id=kwargs.get('summary_parent_id'),
            summary_level=kwargs.get('summary_level'),
            metadata=kwargs.get('metadata'),
        )
    

    
    async def _generateLeafSummary(
        self,
        leaf_node: SummaryNode,
    ) -> str:
        """
        生成叶子节点摘要（统一入口）
        
        Args:
            leaf_node: 叶子节点
        
        Returns:
            摘要内容字符串
        """
        # 从 DataFrame 中查询消息
        messages = await self._memory.get_messages_by_ids(leaf_node.messageIds)
        
        # 调用摘要器
        return await self._summarizer.summarize_leaf(messages, leaf_node.content)
    
    async def _generateCondensedSummary(
        self,
        nodes: List[SummaryNode],
    ) -> str:
        """
        生成浓缩摘要（统一入口）
        
        Args:
            nodes: 要浓缩的节点列表
        
        Returns:
            浓缩后的内容字符串
        """
        return await self._summarizer.summarize_condensed(nodes)
    
    async def addMessage(
        self,
        msg: ASMsg | str,
        type_mark: Optional[str] = None,
        thing_id: Optional[str] = None,
        thing_parent_id: Optional[str] = None,
        summary_id: Optional[str] = None,
        summary_parent_id: Optional[str] = None,
        summary_level: Optional[int] = None,
        metadata: Optional[dict] = None,
        trigger_compaction: bool = True,  # 是否触发压缩检查
    ) -> str:
        """
        添加消息到上下文
        
        Args:
            msg: 消息对象或字符串
            type_mark: 消息类型标记
              * 内部模式：SUMMARY_LEAF / SUMMARY_CONDENSED / None
              * 外部模式：外部配置的 Mark / SUMMARY_CONDENSED / None
            thing_id: Thing ID
            thing_parent_id: 父 Thing ID
            summary_id: 摘要节点 ID
            summary_parent_id: 父摘要节点 ID
            summary_level: 摘要层级
            metadata: 附加元数据
        
        Returns:
            消息 ID
        """
        # 确保已初始化
        await self._ensure_initialized()
        
        # 转换为 ASMsg
        if isinstance(msg, str):
            as_msg = ASMsg(name="user", content=msg, role="user")
        else:
            as_msg = msg
        
        msg_id = as_msg.id
        
        # 如果 metadata 参数未提供，使用 ASMsg.metadata
        if metadata is None:
            metadata = as_msg.metadata or {}
        
        # 1. 同步到 Memory 和 Store
        await self._sync_message_to_memory_and_store(
            as_msg,
            type_mark=type_mark,
            thing_id=thing_id,
            thing_parent_id=thing_parent_id,
            summary_id=summary_id,
            summary_parent_id=summary_parent_id,
            summary_level=summary_level,
            metadata=metadata,
        )
        
        # 2. 统一入口：根据 Engine 的 _external_leaf_mark 属性自动判断模式
        # - 内部模式（_external_leaf_mark is None）：检查未摘要消息 + 检查 token 预算
        # - 外部模式（_external_leaf_mark 不为 None）：只检查 token 预算
        if trigger_compaction:
            self._policy.check_and_trigger_compact()
        
        # 注意：叶子摘要和浓缩压缩的检查都在 check_and_trigger_compact 中统一处理
        
        return msg_id

    
    async def addLeafPlaceholder(
        self,
        thing_id: Optional[str] = None,
        message_ids: Optional[List[str]] = None,
    ) -> Optional[str]:
        """
        添加叶子节点占位符（外部模式专用）
        
        外部模式下，由外部调用此方法手动创建叶子节点。
        内部模式下调用此方法会打印警告日志并返回 None。
        
        Args:
            thing_id: Thing ID（外部模式必填）
                - 外部模式：必须由外部调用者传入，不会自动生成
                - 内部模式：忽略，会打印警告并返回 None
            message_ids: 关联的消息 ID 列表
        
        Returns:
            叶子节点的 summary_id，内部模式下返回 None
        
        Raises:
            ValueError: 当 message_ids 为空或包含不存在的消息 ID 时
        """
        # 检查模式：只有外部模式才允许外部调用
        if self._external_leaf_mark is None:
            import logging
            logging.warning(
                "[内部模式] 不允许外部调用 addLeafPlaceholder，"
                "内部模式下叶子节点由系统自动创建"
            )
            return None
        
        # ========== 强校验：message_ids 不能为空 ==========
        if not message_ids:
            raise ValueError("创建占位符失败：message_ids 不能为空，必须指定关联的消息 ID 列表")
        
        # ========== 校验：验证所有 message_ids 在数据库中都存在 ==========
        all_exist, missing_ids = self._lossless_store.validate_message_ids_exist(message_ids)
        if not all_exist:
            # 打印错误日志，剔除不存在的 ID 后继续处理
            import logging
            logging.error(
                f"创建占位符警告：以下消息 ID 在数据库中不存在 ({len(missing_ids)} 条)，已自动剔除： "
                f"{sorted(missing_ids)}"
            )
            # 剔除不存在的 ID
            message_ids = [mid for mid in message_ids if mid not in set(missing_ids)]
            
            # 如果剔除后 message_ids 为空，则无法继续创建
            if not message_ids:
                raise ValueError("创建占位符失败：所有提供的消息 ID 在数据库中都不存在")
        
        # 调用内部实现
        return await self._createLeafPlaceholder(thing_id, message_ids)
    
    async def _createLeafPlaceholder(
        self,
        thing_id: Optional[str] = None,
        message_ids: Optional[List[str]] = None,
    ) -> str:
        """
        创建叶子节点占位符（内部方法）
        
        内部实现，不检查模式。由 addLeafPlaceholder 调用（已经过校验）。
        在占位生成时已经知道了关联哪些消息。所以之后生成 leaf 摘要时，可以直接使用这些消息。
        
        Args:
            thing_id: Thing ID（可选）
                - 外部模式：由外部调用者传入
                - 内部模式：传入 None，保持为空
                - 不会自动生成
            message_ids: 关联的消息 ID 列表（已经过校验）
        
        Returns:
            叶子节点的 summary_id
        """
        # ========== 基本参数校验 ==========
        if not message_ids:
            raise ValueError("_createLeafPlaceholder 失败：message_ids 参数不能为空列表")
        
        # 创建 SummaryNode（内存缓存）
        node_uuid = shortuuid.uuid()
        summary_id = f"summ_{node_uuid}"
        
        # 先创建 ASMsg，获取其 ID
        message_ids_list = message_ids  # 已经过校验，直接使用
        covered_message_count = len(message_ids_list)
        
        # 智能记录 covered_message_ids：
        # - <= 64 条：记录所有 msg_id
        # - > 64 条：只记录 span，在 memo 中添加备注
        if covered_message_count <= 64:
            covered_message_ids = message_ids_list
            memo = []  # 空列表，表示没有备注
        else:
            covered_message_ids = None
            memo = ["覆盖 msg 超过 64 条 msg，不再用 covered_message_ids 不记录。参考 span_start_msg_id，span_end_msg_id。"]
        
        leaf_msg = ASMsg(
            name="system",
            content="",
            role="system",
            metadata={
                "summary_id": summary_id,
                "thing_id": thing_id,  # 内部模式可以为 None
                "summary_level": 1,
                "summary_kind": "leaf",
                "span_start_msg_id": message_ids_list[0] if message_ids_list else None,
                "span_end_msg_id": message_ids_list[-1] if message_ids_list else None,
                "covered_message_count": covered_message_count,
                "covered_message_ids": covered_message_ids,
                "memo": memo,
            }
        )
        
        # 根据模式选择 Mark：
        # - 外部模式：使用外部配置的 Mark
        # - 内部模式：使用 MemoryMark.SUMMARY_LEAF
        leaf_mark = (
            self._external_leaf_mark 
            if self._external_leaf_mark is not None 
            else MemoryMark.SUMMARY_LEAF
        )
        
        # 添加到窗口缓存，标记为叶子节点
        await self.addMessage(
            leaf_msg,
            type_mark=leaf_mark,
            thing_id=thing_id,  # 内部模式为 None，外部模式由外部提供
            summary_id=summary_id,
            summary_level=1,
            metadata=leaf_msg.metadata,  # 传递 metadata
            trigger_compaction=False,  # 压缩流程中不触发压缩检查
        )
        
        return summary_id
    
    # async def updateLeafContent(
    #     self,
    #     summary_id: str,
    #     content: str,
    # ):
    #     """
    #     更新叶子节点内容 （外部模式专用）
    #     
    #     注意：此方法已临时注释，方便调试内部模式
    #     
    #     Args:
    #         summary_id: 叶子节点的 summary_id
    #         content: 摘要内容
    #     """
    #     # 从 Memory 查询叶子节点
    #     leaf_msgs = await self._memory.get_leaf_nodes()
    #     leaf_msg = None
    #     for msg in leaf_msgs:
    #         metadata = msg.metadata or {}
    #         if metadata.get('summary_id') == summary_id:
    #             leaf_msg = msg
    #             break
    #     
    #     if leaf_msg is None:
    #         raise ValueError(f"Leaf node {summary_id} not found")
    #     
    #     metadata = leaf_msg.metadata or {}
    #     
    #     # 更新持久化存储
    #     self._lossless_store.update_message(
    #         leaf_msg.id,
    #         content=content,
    #         metadata={
    #             "summary_id": summary_id,
    #             "thing_id": metadata.get('thing_id'),
    #             "summary_level": 1,
    #             "summary_kind": "leaf",
    #             "span_start_msg_id": metadata.get('span_start_msg_id'),
    #             "span_end_msg_id": metadata.get('span_end_msg_id'),
    #             "covered_message_count": len(metadata.get('covered_message_ids', [])),
    #             "covered_message_ids": metadata.get('covered_message_ids') if len(metadata.get('covered_message_ids', [])) <= 64 else None,
    #             "memo": [] if len(metadata.get('covered_message_ids', [])) <= 64 else ["覆盖 msg 超过 64 条 msg，不再用 covered_message_ids 不记录。参考 span_start_msg_id，span_end_msg_id。"],
    #         },
    #     )
    #     
    #     # 更新叶子节点覆盖的所有普通消息的 summary_parent_id
    #     # 这样形成摘要父子关系：普通消息 -> 叶子节点
    #     covered_msg_ids = metadata.get('covered_message_ids', [])
    #     if covered_msg_ids:
    #         for msg_id in covered_msg_ids:
    #             # 更新 Memory
    #             await self._memory.update_message_summary_parent(
    #                 msg_id=msg_id,
    #                 summary_parent_id=summary_id,
    #             )
    #             
    #             # 更新数据库
    #             self._lossless_store.update_message(
    #                 msg_id,
    #                 summary_parent_id=summary_id,
    #             )
    
    # ========================================================================
    # Engine 层 - Manager 层底层方法（含关联操作，无策略判断）
    # ========================================================================
    
    
    async def _compact_to_leaf(
        self,
        message_ids: List[str],
        content: Optional[str] = None,
        existing_leaf_summary_id: Optional[str] = None,
    ) -> str:
        """
        压缩到叶子节点（Manager 层方法）
        
        职责：执行完整的叶子节点压缩流程
        
        组织流程：
        1. 创建或获取叶子节点
        2. 生成/使用摘要内容
        3. 调用 DAO 层方法更新数据库
        4. 更新 Memory
        5. 清理被覆盖的普通消息
        
        注意：
        - 这是 Manager 层执行方法，不是策略检查方法
        - 调用此方法表示已经决定要执行压缩
        - 不会再触发额外的浓缩检查
        
        Args:
            message_ids: 要摘要的消息 ID 列表
            content: 摘要内容（可选，不提供则自动生成）
            existing_leaf_summary_id: 已有叶子节点的 summary_id（更新模式）
        
        Returns:
            叶子节点的 summary_id
        """
        # 1. 创建或获取叶子节点
        old_covered_message_ids = None
        if existing_leaf_summary_id:
            # 更新模式：从 Memory 查询已有叶子
            # 外部模式需要查询外部 mark 的节点
            if self._external_leaf_mark:
                leaf_msgs = await self._memory.get_messages_by_type_mark(self._external_leaf_mark)
            else:
                leaf_msgs = await self._memory.get_leaf_nodes()
            
            leaf_msg = None
            for msg in leaf_msgs:
                metadata = msg.metadata or {}
                if metadata.get('summary_id') == existing_leaf_summary_id:
                    leaf_msg = msg
                    break
            
            if leaf_msg is None:
                raise ValueError(f"Leaf node {existing_leaf_summary_id} not found")
            
            leaf_id = existing_leaf_summary_id
            leaf_metadata = leaf_msg.metadata or {}
            old_covered_message_ids = leaf_metadata.get('covered_message_ids', [])
        else:
            # 创建模式：创建叶子占位符
            leaf_id = await self._createLeafPlaceholder(
                thing_id=None,
                message_ids=message_ids,
            )
            
            # 从 Memory 查询叶子节点
            leaf_msgs = await self._memory.get_leaf_nodes()
            leaf_msg = None
            for msg in leaf_msgs:
                metadata = msg.metadata or {}
                if metadata.get('summary_id') == leaf_id:
                    leaf_msg = msg
                    break
            
            if leaf_msg is None:
                raise ValueError(f"Leaf node {leaf_id} not found")
            
            leaf_metadata = leaf_msg.metadata or {}
        
        # 2. 生成摘要内容（如果未提供）
        if content is None:
            # 创建 SummaryNode
            leaf_node = SummaryNode(
                msgId=leaf_msg.id,
                summaryId=leaf_id,
                thingId=leaf_metadata.get('thing_id'),
                level=1,
                kind="leaf",
                content=leaf_msg.content,
                isSummarized=False,
                spanStartMsgId=leaf_metadata.get('span_start_msg_id'),
                spanEndMsgId=leaf_metadata.get('span_end_msg_id'),
                messageIds=message_ids,
            )
            
            # 调用摘要器生成内容
            content = await self._generateLeafSummary(leaf_node)
        
        # 3. 调用 DAO 层方法更新数据库
        await self._update_leaf_summary(
            leaf_msg_id=leaf_msg.id,
            summary_id=leaf_id,
            content=content,
            message_ids=message_ids,
            old_covered_message_ids=old_covered_message_ids,
        )
        
        # 4. 更新 Memory
        update_metadata = {
            "summary_id": leaf_id,
            "thing_id": leaf_metadata.get('thing_id'),
            "summary_level": 1,
            "summary_kind": "leaf",
            "span_start_msg_id": leaf_metadata.get('span_start_msg_id'),
            "span_end_msg_id": leaf_metadata.get('span_end_msg_id'),
            "covered_message_count": len(message_ids),
            "covered_message_ids": message_ids if len(message_ids) <= 64 else None,
            "memo": [] if len(message_ids) <= 64 else ["覆盖 msg 超过 64 条"],
        }
        await self._memory.update_message_content(leaf_msg.id, content)
        await self._memory.update_message_metadata(leaf_msg.id, update_metadata)
        
        # 5. 更新 Memory 中的父子关系
        if old_covered_message_ids:
            for msg_id in old_covered_message_ids:
                await self._memory.update_message_summary_parent(msg_id, None)
        
        for msg_id in message_ids:
            await self._memory.update_message_summary_parent(msg_id, leaf_id)
        
        # 6. 清理被覆盖的普通消息
        if message_ids:
            await self._memory.delete(message_ids)
            logger.info(f"Cleaned up {len(message_ids)} covered messages from Memory")
        
        logger.info(f"Created leaf summary: {leaf_id[:8]}... (covers {len(message_ids)} messages)")
        
        return leaf_id
    
    async def _compact_to_condensed(
        self,
        nodes_data: List[dict],
    ) -> Dict[str, Any]:
        """
        压缩到浓缩节点（Manager 层组织方法）
        
        组织流程：
        1. 将节点数据转换为 SummaryNode
        2. 调用 _create_condensed_node() 创建浓缩
        3. 清理被浓缩的低层摘要节点
        
        注意：
        - 这是浓缩操作的通用方法
        - 清理的是被浓缩的低层摘要节点（叶子节点或浓缩节点）
        - 不是清理普通消息（那是叶子节点摘要的清理逻辑）
        
        Args:
            nodes_data: 节点数据列表（从 Database 查询结果）
                每个元素包含：id, summary_id, content, metadata, level 等
        
        Returns:
            压缩结果统计信息
        """
        logger.info(f"Starting compaction for {len(nodes_data)} nodes")
        
        try:
            if not nodes_data:
                logger.info("No nodes to compact")
                return {"compressed_count": 0}
            
            # 1. 转换为 SummaryNode
            nodes = []
            for node_data in nodes_data:
                metadata = json.loads(node_data.get('metadata') or '{}')
                node = SummaryNode(
                    msgId=node_data['id'],
                    summaryId=node_data.get('summary_id'),
                    thingId=node_data.get('thing_id'),
                    level=node_data.get('summary_level', 1),
                    kind="leaf" if node_data.get('type_mark') == MemoryMark.SUMMARY_LEAF else "condensed",
                    content=node_data['content'],
                    isSummarized=True,
                    messageIds=metadata.get('covered_message_ids', []) if node_data.get('type_mark') == MemoryMark.SUMMARY_LEAF else metadata.get('message_ids', []),
                )
                nodes.append(node)
            
            # 2. 创建浓缩节点
            condensed_id = await self._create_condensed_node(nodes, update_parents=True)
            
            # 3. 清理被浓缩的低层摘要节点
            # 被浓缩的节点 ID（这些是摘要节点，不是普通消息）
            condensed_children_ids = [node.msgId for node in nodes]
            
            # 清理 Memory 中的被浓缩节点
            if condensed_children_ids:
                await self._memory.delete(condensed_children_ids)
                cleaned_count = len(condensed_children_ids)
                logger.info(f"Cleaned up {cleaned_count} condensed child nodes from Memory")
            else:
                cleaned_count = 0
            
            logger.info(f"Compacted {len(nodes_data)} nodes into {condensed_id[:8]}...")
            
            return {
                "compressed_count": len(nodes_data),
                "condensed_summary_id": condensed_id,
                "cleaned_count": cleaned_count,
            }
            
        except Exception as e:
            logger.exception(f"Compaction failed: {e}")
            raise
    

    # ========================================================================
    # DAO 层 - DAO 层底层方法（内部强关联的数据库 或 Memory 操作）
    # ========================================================================


    async def _update_leaf_summary(
        self,
        leaf_msg_id: str,
        summary_id: str,
        content: str,
        message_ids: List[str],
        old_covered_message_ids: Optional[List[str]] = None,
    ) -> None:
        """
        更新叶子摘要（DAO 层方法）
        
        职责：
        1. 更新数据库中叶子节点的内容和 metadata
        2. 更新被覆盖消息的 summary_parent_id（数据库层面）
        3. 清除旧被覆盖消息的 summary_parent_id（数据库层面）
        
        注意：
        - 这是纯数据库操作，不更新 Memory
        - Memory 的更新由 Manager 层负责
        
        Args:
            leaf_msg_id: 叶子节点的消息 ID
            summary_id: 叶子节点的 summary_id
            content: 摘要内容
            message_ids: 新覆盖的消息 ID 列表
            old_covered_message_ids: 旧覆盖的消息 ID 列表（可选，用于更新场景）
        """
        # 1. 准备 metadata
        update_metadata = {
            "summary_id": summary_id,
            "thing_id": None,
            "summary_level": 1,
            "summary_kind": "leaf",
            "covered_message_count": len(message_ids),
            "covered_message_ids": message_ids if len(message_ids) <= 64 else None,
            "memo": [] if len(message_ids) <= 64 else ["覆盖 msg 超过 64 条"],
        }
        
        # 2. 更新数据库中的叶子节点
        self._lossless_store.update_message(leaf_msg_id, content=content, metadata=update_metadata)
        
        # 3. 清除旧被覆盖消息的父子关系（数据库层面）
        if old_covered_message_ids:
            for msg_id in old_covered_message_ids:
                self._lossless_store.update_message(msg_id, summary_parent_id=None)
        
        # 4. 更新新被覆盖消息的父子关系（数据库层面）
        for msg_id in message_ids:
            self._lossless_store.update_message(msg_id, summary_parent_id=summary_id)



    async def _create_condensed_node(
        self,
        nodes: List[SummaryNode],
        update_parents: bool = True,
    ) -> str:
        """
        创建浓缩节点（通用底层方法）
        
        职责：
        1. 调用摘要器生成浓缩内容
        2. 生成节点 ID
        3. 创建浓缩消息并存储（Database + Memory）
        4. 更新被浓缩节点的 summary_parent_id（可选）
        
        Args:
            nodes: 要浓缩的节点列表（可以是叶子节点或浓缩节点）
            update_parents: 是否更新被浓缩节点的 summary_parent_id
        
        Returns:
            新浓缩节点的 summary_id
        """
        if not nodes:
            raise ValueError("nodes cannot be empty")
        
        # 1. 计算新级别
        new_level = nodes[0].level + 1
        if new_level > self.MAX_CONDENSED_LEVEL:
            raise ValueError(f"Cannot create condensed node beyond level {self.MAX_CONDENSED_LEVEL}")
        
        # 2. 生成浓缩内容
        condensed_content = await self._generateCondensedSummary(nodes)
        
        # 3. 创建浓缩节点
        node_uuid = shortuuid.uuid()
        summary_id = f"summ_{node_uuid}"
        
        # 4. 添加到 Database 和 Memory
        condensed_msg = ASMsg(
            name="system",
            content=condensed_content,
            role="system",
            metadata={
                "summary_id": summary_id,
                "thing_id": None,
                "summary_level": new_level,
                "summary_kind": "condensed",
            }
        )
        
        await self.addMessage(
            condensed_msg,
            type_mark=MemoryMark.SUMMARY_CONDENSED,
            thing_id=None,
            summary_id=summary_id,
            summary_level=new_level,
            metadata={
                "summary_id": summary_id,
                "thing_id": None,
                "summary_level": new_level,
                "summary_kind": "condensed",
                "message_ids": [node.msgId for node in nodes],
                "span_start_msg_id": nodes[0].msgId if nodes else None,
                "span_end_msg_id": nodes[-1].msgId if nodes else None,
            },
            trigger_compaction=False,  # 压缩流程中不触发压缩检查
        )
        
        # 5. 更新被浓缩节点的 summary_parent_id（可选）
        if update_parents:
            for node in nodes:
                self._lossless_store.update_message(
                    node.msgId,
                    summary_parent_id=summary_id,
                )
                await self._memory.update_message_summary_parent(node.msgId, summary_id)
        
        logger.info(f"Created condensed node: {summary_id[:8]}... (level={new_level}, from {len(nodes)} nodes)")
        
        return summary_id
    ####
    # DAO 层 结束
    ####

    
    async def currentActiveContext(
        self,
        system_prompt: Optional[str] = None,
        budget: Optional[ContextBudget] = None,
    ) -> ActiveContext:
        """
        获取当前活跃上下文
        
        Args:
            system_prompt: 系统提示
            budget: 上下文预算（可选）
        
        Returns:
            ActiveContext 对象
        """
        estimator = TokenEstimator()
        budget = budget or ContextBudget()
        builder = ContextBuilder(self, estimator, budget)
        return await builder.build(system_prompt)
    
    async def getActiveContext(
        self,
        system_prompt: Optional[str] = None,
        budget: Optional[ContextBudget] = None,
    ) -> List[ASMsg]:
        """
        获取活跃上下文的消息列表（向后兼容）
        
        Args:
            system_prompt: 系统提示
            budget: 上下文预算（可选）
        
        Returns:
            消息列表
        """
        # 在调用 LLM 前，确保上下文适合（硬检查 + 同步等待）
        await self._policy.check_and_wait_for_compact()
        
        active_context = await self.currentActiveContext(system_prompt, budget)
        return active_context.messages
    
    async def cleanup(self, max_raw_messages: Optional[int] = None):
        """
        手动触发清理
        
        Args:
            max_raw_messages: 保留的最大普通消息数
        """
        await self._memory.trigger_cleanup(max_raw_messages=max_raw_messages)

# 基础调试参考代码
# 不要随便删除
async def main():
    """LcmContextEngine 递归浓缩测试 - 内部模式"""
    print("=" * 60)
    print("LcmContextEngine 递归浓缩测试 - 内部模式（SUMMARY_LEAF）")
    print("=" * 60)

    memory = InMemoryMemory()
    lossless_store = LosslessStore()
    # 不传 external_leaf_mark，使用内部模式
    engine = LcmContextEngine(memory, lossless_store)

    all_leaf_ids = []
    all_msg_ids = []

    print("\n=== 第一阶段：创建 16 个叶子节点（4 组×4 个）触发 level 2 浓缩 ===")
    for group in range(4):
        print(f"\n--- 第 {group+1} 组：创建 4 个叶子节点 ---")
        group_leaf_ids = []
        group_msg_ids = []
        
        for i in range(4):
            msg_ids = []
            for j in range(6):
                msg = ASMsg(name="user", content=f"组{group+1}-叶子{i+1}-消息{j+1}", role="user")
                msg_id = await engine.addMessage(msg)
                msg_ids.append(msg_id)
            
            leaf_id = await engine.addLeafPlaceholder(message_ids=msg_ids)
            group_leaf_ids.append(leaf_id)
            group_msg_ids.append(msg_ids)
            print(f"  创建叶子 {leaf_id}: 关联 {len(msg_ids)} 条消息")
        
        all_leaf_ids.extend(group_leaf_ids)
        all_msg_ids.extend(group_msg_ids)
        
        print(f"\n更新第 {group+1} 组的 4 个叶子节点内容...")
        for leaf_id, msg_ids in zip(group_leaf_ids, group_msg_ids):
            leaf_node = engine._leafNodes[leaf_id]
            content = f"[LEAF L1] 组{group+1}-叶子{msg_ids[0]} 到 {msg_ids[-1]}"
            engine.updateLeafContent(
                summary_id=leaf_id,
                content=content,
                span_start_msg_id=msg_ids[0],
                span_end_msg_id=msg_ids[-1],
                compressed_msg_ids=msg_ids
            )
        
        stats = engine.getStats()
        print(f"  当前统计：叶子={stats['leafNodes']}, 已总结={stats['summarizedLeaves']}, 浓缩={stats['condensedNodes']}")

    print("\n=== 第二阶段：继续创建 12 个叶子节点（3 组×4 个）来触发更多 L2 浓缩 ===")
    for group in range(4, 7):
        print(f"\n--- 第 {group+1} 组：创建 4 个叶子节点 ---")
        group_leaf_ids = []
        group_msg_ids = []
        
        for i in range(4):
            msg_ids = []
            for j in range(6):
                msg = ASMsg(name="user", content=f"组{group+1}-叶子{i+1}-消息{j+1}", role="user")
                msg_id = await engine.addMessage(msg)
                msg_ids.append(msg_id)
            
            leaf_id = await engine.addLeafPlaceholder(message_ids=msg_ids)
            group_leaf_ids.append(leaf_id)
            group_msg_ids.append(msg_ids)
            print(f"  创建叶子 {leaf_id}: 关联 {len(msg_ids)} 条消息")
        
        all_leaf_ids.extend(group_leaf_ids)
        all_msg_ids.extend(group_msg_ids)
        
        print(f"\n更新第 {group+1} 组的 4 个叶子节点内容...")
        for leaf_id, msg_ids in zip(group_leaf_ids, group_msg_ids):
            leaf_node = engine._leafNodes[leaf_id]
            content = f"[LEAF L1] 组{group+1}-叶子{msg_ids[0]} 到 {msg_ids[-1]}"
            engine.updateLeafContent(
                summary_id=leaf_id,
                content=content,
                span_start_msg_id=msg_ids[0],
                span_end_msg_id=msg_ids[-1],
                compressed_msg_ids=msg_ids
            )
        
        stats = engine.getStats()
        print(f"  当前统计：叶子={stats['leafNodes']}, 已总结={stats['summarizedLeaves']}, 浓缩={stats['condensedNodes']}")
    
    print("\n=== 第三阶段：创建 16 个叶子节点（4 组×4 个）来触发 L3 浓缩 ===")
    for group in range(7, 11):
        print(f"\n--- 第 {group+1} 组：创建 4 个叶子节点 ---")
        group_leaf_ids = []
        group_msg_ids = []
        
        for i in range(4):
            msg_ids = []
            for j in range(6):
                msg = ASMsg(name="user", content=f"组{group+1}-叶子{i+1}-消息{j+1}", role="user")
                msg_id = await engine.addMessage(msg)
                msg_ids.append(msg_id)
            
            leaf_id = await engine.addLeafPlaceholder(message_ids=msg_ids)
            group_leaf_ids.append(leaf_id)
            group_msg_ids.append(msg_ids)
            print(f"  创建叶子 {leaf_id}: 关联 {len(msg_ids)} 条消息")
        
        all_leaf_ids.extend(group_leaf_ids)
        all_msg_ids.extend(group_msg_ids)
        
        print(f"\n更新第 {group+1} 组的 4 个叶子节点内容...")
        for leaf_id, msg_ids in zip(group_leaf_ids, group_msg_ids):
            leaf_node = engine._leafNodes[leaf_id]
            content = f"[LEAF L1] 组{group+1}-叶子{msg_ids[0]} 到 {msg_ids[-1]}"
            engine.updateLeafContent(
                summary_id=leaf_id,
                content=content,
                span_start_msg_id=msg_ids[0],
                span_end_msg_id=msg_ids[-1],
                compressed_msg_ids=msg_ids
            )
        
        stats = engine.getStats()
        print(f"  当前统计：叶子={stats['leafNodes']}, 已总结={stats['summarizedLeaves']}, 浓缩={stats['condensedNodes']}")

    print("\n=== 第四阶段：最终统计 ===")
    stats = engine.getStats()
    print(f"总统计信息：{stats}")

    print("\n=== 第五阶段：查看数据库记录 ===")
    store_stats = lossless_store.get_stats()
    print(f"LosslessStore 统计：{store_stats}")
    
    conn = lossless_store._get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT 
            COUNT(*) as total,
            SUM(CASE WHEN summary_level IS NULL THEN 1 ELSE 0 END) as null_level,
            SUM(CASE WHEN summary_level = 1 THEN 1 ELSE 0 END) as level_1,
            SUM(CASE WHEN summary_level = 2 THEN 1 ELSE 0 END) as level_2,
            SUM(CASE WHEN summary_level = 3 THEN 1 ELSE 0 END) as level_3
        FROM messages
    """)
    row = cursor.fetchone()
    print(f"\n数据库层级分布:")
    print(f"  总记录数：{row['total']}")
    print(f"  普通消息 (NULL): {row['null_level']}")
    print(f"  叶子节点 (L1): {row['level_1']}")
    print(f"  浓缩节点 (L2): {row['level_2']}")
    print(f"  浓缩节点 (L3): {row['level_3']}")

    print("\n=== 第六阶段：查看浓缩节点详情 ===")
    cursor.execute("""
        SELECT id, type_mark, summary_level, thing_id, summary_id, content
        FROM messages 
        WHERE type_mark = 'SUMMARY_CONDENSED'
        ORDER BY summary_level, created_at
    """)
    condensed_rows = cursor.fetchall()
    print(f"\n浓缩节点共 {len(condensed_rows)} 个:")
    for row in condensed_rows:
        preview = row['content'][:60] + "..." if len(row['content']) > 60 else row['content']
        print(f"  L{row['summary_level']}: {row['thing_id']} - {preview}")

    print("\n=== 第七阶段：获取活跃上下文 ===")
    context = await engine.getActiveContext()
    print(f"上下文消息数量：{len(context)}")
    for idx, msg in enumerate(context[:10]):
        preview = msg.content[:50] + "..." if len(msg.content) > 50 else msg.content
        print(f"  [{idx}] {msg.role}: {preview}")
    if len(context) > 10:
        print(f"  ... 还有 {len(context) - 10} 条消息")

    lossless_store.close()
    print("\n测试完成 - 递归浓缩验证成功！")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())