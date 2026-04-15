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
# 轻量扩展 InMemoryMemory - 提供 hook 机制
# ============================================================================

HookCallback = Callable[[Dict[str, Any]], Awaitable[None]]


class LcmInMemoryMemory(InMemoryMemory):
    """
    为 LCM 扩展的 InMemoryMemory
    
    提供通用的 hook 机制，支持：
    1. after_add: add 消息后触发
    2. before_cleanup: 清理前触发
    3. after_cleanup: 清理后触发
    
    通过参数注入提供：
    1. 内部数据结构（content, size 等）
    2. 外部方法的重要参数（budget, max_count 等）
    3. 清理方法本身
    """
    
    def __init__(
        self,
        hooks: Optional[Dict[str, HookCallback]] = None,
        hook_params: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """
        初始化扩展的 InMemoryMemory
        
        Args:
            hooks: Hook 回调函数字典
                - "after_add": add 消息后触发
                - "before_cleanup": 清理前触发
                - "after_cleanup": 清理后触发
            hook_params: 传递给 hook 的参数
                - "max_raw_messages": 保留的最大普通消息数
                - "max_tokens": token 预算
                - "fresh_tail_count": 保护的新鲜消息数
                - 其他自定义参数
            **kwargs: 传递给父类的参数
        """
        super().__init__()
        self._hooks = hooks or {}
        self._hook_params = hook_params or {}
    
    async def add(
        self,
        memories: ASMsg | List[ASMsg] | None,
        marks: str | List[str] | None = None,
        allow_duplicates: bool = False,
        **kwargs: Any,
    ) -> None:
        """重写 add 方法，添加后触发 after_add hook"""
        # 调用父类的 add
        await super().add(memories, marks, allow_duplicates, **kwargs)
        
        # 触发 after_add hook
        if "after_add" in self._hooks:
            hook_data = {
                # 内部数据结构
                "memory": self,
                "content": self.content,
                "size": len(self.content),
                
                # 本次添加的消息
                "added_messages": memories if isinstance(memories, list) else [memories] if memories else [],
                "added_marks": marks,
                
                # 外部注入的参数
                **self._hook_params,
            }
            try:
                await self._hooks["after_add"](hook_data)
            except Exception as e:
                # Hook 异常不影响 add 操作
                import logging
                logging.warning(f"after_add hook failed: {e}")
    
    async def cleanup_window(
        self,
        max_raw_messages: Optional[int] = None,
        hook_data: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        清理窗口：删除超出数量的普通消息（无 mark 的）
        
        Args:
            max_raw_messages: 保留的最大普通消息数，默认使用 hook_params 的值
            hook_data: 可选的 hook 数据
        
        Returns:
            删除的消息数量
        """
        # 触发 before_cleanup hook
        if "before_cleanup" in self._hooks:
            if hook_data is None:
                hook_data = {}
            hook_data.update({
                "memory": self,
                "content": self.content,
                "size": len(self.content),
                **self._hook_params,
            })
            try:
                await self._hooks["before_cleanup"](hook_data)
            except Exception as e:
                import logging
                logging.warning(f"before_cleanup hook failed: {e}")
        
        # 默认清理逻辑：按条数清理
        max_count = max_raw_messages or self._hook_params.get("max_raw_messages", 500)
        
        # 获取所有普通消息（按顺序）
        raw_msgs = [
            msg for msg, marks in self.content
            if not marks
        ]
        
        if len(raw_msgs) <= max_count:
            return 0
        
        # 删除最旧的 N 条
        to_delete_count = len(raw_msgs) - max_count
        to_delete_ids = [msg.id for msg in raw_msgs[:to_delete_count]]
        
        deleted_count = await self.delete(to_delete_ids)
        
        # 触发 after_cleanup hook
        if "after_cleanup" in self._hooks:
            if hook_data is None:
                hook_data = {}
            hook_data.update({
                "memory": self,
                "deleted_count": deleted_count,
                "remaining_size": len(self.content),
                **self._hook_params,
            })
            try:
                await self._hooks["after_cleanup"](hook_data)
            except Exception as e:
                import logging
                logging.warning(f"after_cleanup hook failed: {e}")
        
        return deleted_count
    
    async def trigger_cleanup(self, **kwargs) -> int:
        """
        触发清理（供外部调用）
        
        Args:
            **kwargs: 覆盖 hook_params 的参数
        
        Returns:
            删除的消息数量
        """
        # 临时更新参数
        old_params = self._hook_params.copy()
        self._hook_params.update(kwargs)
        
        try:
            return await self.cleanup_window()
        finally:
            # 恢复参数
            self._hook_params = old_params
    
    async def get_raw_messages(self) -> List[ASMsg]:
        """获取所有普通消息（无 mark 的）"""
        return [msg for msg, marks in self.content if not marks]
    
    async def get_messages_by_mark(self, mark: str) -> List[ASMsg]:
        """获取指定 mark 的所有消息"""
        return await self.get_memory(mark=mark)
    
    async def get_all_messages_grouped(
        self,
        leaf_mark: Optional[str] = None,
    ) -> Dict[str, List[ASMsg]]:
        """
        获取所有消息并按类型分组
        
        Args:
            leaf_mark: 叶子节点的 Mark（可选）
                - None: 使用默认逻辑识别
                - 有值：使用指定的 Mark
        
        Returns:
            {
                "raw": [...],  # 普通消息
                "leaf": [...],  # 叶子节点
                "condensed": [...]  # 浓缩节点
            }
        """
        # 直接访问 self.content 获取 (msg, marks) 元组
        result = {
            "raw": [],
            "leaf": [],
            "condensed": [],
        }
        
        for msg, marks in self.content:
            if not marks:
                result["raw"].append(msg)
            elif leaf_mark is not None and marks == leaf_mark:
                result["leaf"].append(msg)
            elif MemoryMark.SUMMARY_CONDENSED in marks:
                result["condensed"].append(msg)
        
        return result



# ============================================================================
# 核心类定义
# ============================================================================

class ContextBuilder:
    """
    上下文构建器 - 从 LcmInMemoryMemory 提取消息并组装 ActiveContext
    
    构建策略:
    1. 从 LcmInMemoryMemory 提取所有消息（按 mark 分类）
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
    3. 窗口缓存管理（使用 LcmInMemoryMemory）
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
        memory: Optional[LcmInMemoryMemory] = None,
        lossless_store: Optional[LosslessStore] = None,
        cleanup_strategy: str = "auto",  # "auto", "manual", "token_based"
        external_leaf_mark: Optional[str] = None,  # 外部 Leaf Mark，有值则启用外部模式
        messages_per_leaf: int = DEFAULT_MESSAGES_PER_LEAF,  # 内部模式：每个叶子节点包含的普通消息数
        summarizer: Optional[SummarizerBase] = None,  # 摘要器实例
        model: Optional[ChatModelBase] = None,  # LLM 模型（用于自动创建 LLMSummarizer）
        **kwargs,
    ):
        """
        初始化 LCM 引擎
        
        Args:
            memory: LcmInMemoryMemory 实例（可选，默认创建）
            lossless_store: LosslessStore 实例（可选，默认创建）
            cleanup_strategy: 清理策略
                - "auto": 每次 add 后自动清理
                - "manual": 手动触发清理
                - "token_based": 基于 token 的清理
            external_leaf_mark: 外部 Leaf 节点 Mark
                - None: 内部模式，使用 SUMMARY_LEAF，自动触发浓缩
                - 有值：外部模式，使用配置的 Mark，不自动触发浓缩
                - 这是外部/内部 Leaf 逻辑的快速开关
            messages_per_leaf: 内部模式：每个叶子节点包含的普通消息数
            summarizer: 摘要器实例
                - None: 根据 model 参数自动选择
                - SummarizerBase 实例：使用指定的摘要器
            model: LLM 模型（用于自动创建 LLMSummarizer）
                - None: 使用 SimpleSummarizer（简单拼接）
                - ChatModelBase 实例：使用 LLMSummarizer
            **kwargs: 其他参数
                - max_raw_messages: 保留的最大普通消息数（默认 500）
                - max_tokens: token 预算（默认 50000）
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
        
        # 根据策略配置 hooks
        if cleanup_strategy == "auto":
            hooks = {
                "after_add": self._auto_cleanup_hook,
            }
            hook_params = {
                "max_raw_messages": kwargs.get("max_raw_messages", 500),
            }
        elif cleanup_strategy == "token_based":
            hooks = {
                "after_add": self._token_based_cleanup_hook,
            }
            hook_params = {
                "max_tokens": kwargs.get("max_tokens", 50000),
            }
        else:  # manual
            hooks = {}
            hook_params = {
                "max_raw_messages": kwargs.get("max_raw_messages", 500),
            }
        
        self._memory = memory or LcmInMemoryMemory(
            hooks=hooks,
            hook_params=hook_params,
        )
        self._lossless_store = lossless_store or LosslessStore()
        
        # 内存缓存（摘要节点的完整信息）
        self._leafNodes: Dict[str, SummaryNode] = {}
        self._condensedNodes: List[SummaryNode] = []
        self._messageStore: Dict[str, ASMsg] = {}
        self._messageOrder: List[str] = []
    
    async def _auto_cleanup_hook(self, hook_data: Dict[str, Any]):
        """自动清理 hook"""
        memory: LcmInMemoryMemory = hook_data["memory"]
        await memory.cleanup_window()
    
    async def _token_based_cleanup_hook(self, hook_data: Dict[str, Any]):
        """基于 token 的清理 hook"""
        memory: LcmInMemoryMemory = hook_data["memory"]
        max_tokens = hook_data.get("max_tokens", 50000)
        estimator = TokenEstimator()
        
        # 计算当前 token 数
        current_tokens = sum(
            estimator.estimate(msg.content)
            for msg, marks in memory.content
            if not marks  # 只计算普通消息
        )
        
        if current_tokens <= max_tokens:
            return
        
        # 删除旧消息直到满足条件
        to_delete = []
        for msg, marks in memory.content:
            if marks:  # 跳过摘要节点
                continue
            to_delete.append(msg.id)
            current_tokens -= estimator.estimate(msg.content)
            if current_tokens <= max_tokens:
                break
        
        await memory.delete(to_delete)
    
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
        # 从 messageIds 获取消息
        messages = []
        for msg_id in leaf_node.messageIds:
            if msg_id in self._messageStore:
                messages.append(self._messageStore[msg_id])
        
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
        # 转换为 ASMsg
        if isinstance(msg, str):
            as_msg = ASMsg(name="user", content=msg, role="user")
        else:
            as_msg = msg
        
        msg_id = as_msg.id
        
        # 如果 metadata 参数未提供，使用 ASMsg.metadata
        if metadata is None:
            metadata = as_msg.metadata or {}
        
        # 1. 先添加到持久化存储（LosslessStore）
        try:
            self._lossless_store.add_message(
                msg_id=msg_id,
                role=as_msg.role,
                content=as_msg.content,
                type_mark=type_mark,
                thing_id=thing_id,
                thing_parent_id=thing_parent_id,
                summary_id=summary_id,
                summary_parent_id=summary_parent_id,
                summary_level=summary_level,
                metadata=metadata,
            )
        except Exception as e:
            # 记录异常，但不影响后续操作
            print(f"[Warning] LosslessStore.add_message 失败：{e}")
            # 继续执行，不影响内存缓存
        
        # 2. 添加到内存缓存（_messageStore 和 _messageOrder）
        self._messageStore[msg_id] = as_msg
        self._messageOrder.append(msg_id)
        
        # 3. 添加到 LcmInMemoryMemory（自动触发清理 hook）
        await self._memory.add(as_msg, marks=type_mark)
        
        # 4. 内部模式：检测是否需要自动创建叶子节点
        if self._external_leaf_mark is None and type_mark is None:
            # 内部模式且是普通消息，检查是否需要创建叶子节点
            # 检查逻辑：查询数据库中未被 leaf 覆盖的普通消息数量
            await self._checkAndAutoCreateLeaf()
        
        # 5. 浓缩检查已移到 updateLeafContent 中
        # 因为浓缩需要叶子节点 isSummarized=True
        
        return msg_id
    
    async def _checkAndAutoCreateLeaf(self):
        """
        内部模式：检查是否需要自动创建叶子节点（优化版）
        
        通过查询数据库，找到未被 leaf 覆盖的普通消息，如果数量达到阈值则创建叶子节点。
        
        策略：
        1. 先 COUNT 查询总量，判断是否超过阈值
        2. 只有超过阈值时才查询具体消息列表
        3. 查询时直接按 sequence_id 排序，限制数量
        4. 保留最近 reserve_count 条消息（保留短期记忆）
        """
        # 保留最近的消息数量（短期记忆）
        reserve_count = 8
        
        # Step 1: 先 COUNT 查询总量
        total_count = self._lossless_store.count_unsummarized_messages()
        
        # Step 2: 判断是否需要处理
        # 需要：总量 > messages_per_leaf + reserve_count
        if total_count <= self._messages_per_leaf + reserve_count:
            return  # 消息不够，不触发
        
        # Step 3: 查询具体消息列表（已按 sequence_id 排序）
        # 只查询需要摘要的消息数量
        unsummarized_msgs = self._lossless_store.get_unsummarized_messages(
            limit=self._messages_per_leaf
        )
        
        if not unsummarized_msgs:
            return
        
        # Step 4: 提取消息 ID（查询结果已经按 sequence_id 排序，由远到近）
        message_ids = [msg['id'] for msg in unsummarized_msgs]
        
        # Step 5: 创建叶子节点并生成摘要
        await self._createLeafAndSummarize(message_ids)
    
    async def _createLeafAndSummarize(self, message_ids: List[str]):
        """
        创建叶子节点并生成摘要（内部模式）
        
        Args:
            message_ids: 要摘要的消息 ID 列表（由远到近）
        """
        if not message_ids:
            return
        
        # 创建叶子占位符
        # 内部模式下 thing_id=None，忽略 Thing 概念
        leaf_id = await self._createLeafPlaceholder(
            thing_id=None,
            message_ids=message_ids,
        )
        
        print(f"[内部模式] 自动创建叶子节点：{leaf_id[:8]}... (包含 {len(message_ids)} 条消息)")
        
        # 自动生成摘要
        await self.generateLeafSummary(leaf_id)
    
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
        """
        # 检查模式：只有外部模式才允许外部调用
        if self._external_leaf_mark is None:
            import logging
            logging.warning(
                "[内部模式] 不允许外部调用 addLeafPlaceholder，"
                "内部模式下叶子节点由系统自动创建"
            )
            return None
        
        # 调用内部实现
        return await self._createLeafPlaceholder(thing_id, message_ids)
    
    async def _createLeafPlaceholder(
        self,
        thing_id: Optional[str] = None,
        message_ids: Optional[List[str]] = None,
    ) -> str:
        """
        创建叶子节点占位符（内部方法）
        
        内部实现，不检查模式。由内部模式自动创建或外部模式验证后调用。
        
        Args:
            thing_id: Thing ID（可选）
                - 外部模式：由外部调用者传入
                - 内部模式：传入 None，保持为空
                - 不会自动生成
            message_ids: 关联的消息 ID 列表
        
        Returns:
            叶子节点的 summary_id
        """
        # 创建 SummaryNode（内存缓存）
        node_uuid = shortuuid.uuid()
        summary_id = f"summ_{node_uuid}"
        
        # 先创建 ASMsg，获取其 ID
        message_ids_list = message_ids or []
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
        
        # 创建 SummaryNode，使用 leaf_msg.id 作为 msgId
        leaf_node = SummaryNode(
            msgId=leaf_msg.id,  # 使用 ASMsg 的 ID
            summaryId=summary_id,
            thingId=leaf_msg.metadata["thing_id"],
            level=1,
            kind="leaf",
            content="",
            isSummarized=False,
            spanStartMsgId=leaf_msg.metadata["span_start_msg_id"],
            spanEndMsgId=leaf_msg.metadata["span_end_msg_id"],
            messageIds=message_ids_list,
        )
        self._leafNodes[summary_id] = leaf_node
        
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
            thing_id=leaf_node.thingId,
            summary_id=summary_id,
            summary_level=1,
        )
        
        return summary_id
    
    async def updateLeafContent(
        self,
        summary_id: str,
        content: str,
    ):
        """
        更新叶子节点内容
        
        Args:
            summary_id: 叶子节点的 summary_id
            content: 摘要内容
        """
        if summary_id not in self._leafNodes:
            raise ValueError(f"Leaf node {summary_id} not found")
        
        leaf_node = self._leafNodes[summary_id]
        leaf_node.content = content
        leaf_node.isSummarized = True
        
        # 更新持久化存储
        self._lossless_store.update_message(
            leaf_node.msgId,
            content=content,
            metadata={
                "summary_id": summary_id,
                "thing_id": leaf_node.thingId,
                "summary_level": 1,
                "summary_kind": "leaf",
                "span_start_msg_id": leaf_node.spanStartMsgId,
                "span_end_msg_id": leaf_node.spanEndMsgId,
                "covered_message_count": len(leaf_node.messageIds),
                "covered_message_ids": leaf_node.messageIds if len(leaf_node.messageIds) <= 64 else None,
                "memo": [] if len(leaf_node.messageIds) <= 64 else ["覆盖 msg 超过 64 条 msg，不再用 covered_message_ids 不记录。参考 span_start_msg_id，span_end_msg_id。"],
            },
        )
        
        # 更新叶子节点覆盖的所有普通消息的 summary_parent_id
        # 这样形成摘要父子关系：普通消息 -> 叶子节点
        if leaf_node.messageIds:
            for msg_id in leaf_node.messageIds:
                self._lossless_store.update_message(
                    msg_id,
                    summary_parent_id=summary_id,
                )
        
        # 更新摘要后，检查是否需要浓缩
        await self._checkAndCompact()
    
    async def generateLeafSummary(
        self,
        summary_id: str,
        message_ids: Optional[List[str]] = None,
    ) -> str:
        """
        生成叶子节点摘要（统一入口，支持内部和外部模式）
        
        Args:
            summary_id: 叶子节点的 summary_id
            message_ids: 要摘要的消息 ID 列表（可选）
                - 外部模式：必须提供，用于指定要摘要的消息
                - 内部模式：不需要提供，自动从 _pending_messages 获取
        
        Returns:
            生成的摘要内容
        
        Raises:
            ValueError: 当叶子节点不存在或外部模式未提供 message_ids 时
        
        逻辑说明:
            - 外部模式：使用外部提供的 message_ids 进行摘要
            - 内部模式：自动从 _pending_messages 获取需要摘要的消息
        """
        if summary_id not in self._leafNodes:
            raise ValueError(f"Leaf node {summary_id} not found")
        
        leaf_node = self._leafNodes[summary_id]
        
        # 根据模式处理 message_ids
        if self._external_leaf_mark is not None:
            # 外部模式：必须提供 message_ids
            if not message_ids:
                raise ValueError(f"外部模式下 generateLeafSummary 必须提供 message_ids")
            
            # 使用外部提供的 message_ids 更新叶子节点
            leaf_node.messageIds = message_ids
            leaf_node.spanStartMsgId = message_ids[0]
            leaf_node.spanEndMsgId = message_ids[-1]
            
            print(f"[外部模式] 生成 Leaf 摘要：{summary_id}")
            print(f"  包含消息数：{len(message_ids)}")
            print(f"  Span: {leaf_node.spanStartMsgId} 至 {leaf_node.spanEndMsgId}")
        else:
            # 内部模式：使用已有的 messageIds（在 _auto_create_leaf 中已设置）
            if not leaf_node.messageIds:
                raise ValueError(f"内部模式下叶子节点没有 messageIds，应该先调用 _auto_create_leaf")
            
            print(f"[内部模式] 生成 Leaf 摘要：{summary_id}")
            print(f"  包含消息数：{len(leaf_node.messageIds)}")
            print(f"  Span: {leaf_node.spanStartMsgId} 至 {leaf_node.spanEndMsgId}")
        
        # 调用统一的摘要生成方法
        content = await self._generateLeafSummary(leaf_node)
        
        # 更新叶子节点内容（同时更新数据库和建立父子关系）
        await self.updateLeafContent(summary_id, content)
        
        return content
    
    async def updateLeafSummaryByMsgId(
        self,
        msg_id: str,
        content: str,
    ):
        """
        快速更新叶子节点摘要（通过 msg.id 指定）
        
        外部模式下的便捷方法，允许通过消息 ID 快速更新摘要内容。
        
        Args:
            msg_id: 叶子节点的消息 ID（ASMsg.id）
            content: 摘要内容
        
        Raises:
            ValueError: 当 msg_id 对应的叶子节点不存在时
        """
        # 遍历查找对应的叶子节点
        target_summary_id = None
        for summary_id, leaf_node in self._leafNodes.items():
            if leaf_node.msgId == msg_id:
                target_summary_id = summary_id
                break
        
        if target_summary_id is None:
            raise ValueError(f"Leaf node with msg_id {msg_id} not found")
        
        # 调用 updateLeafContent
        await self.updateLeafContent(target_summary_id, content)
        print(f"[外部模式] 通过 msg_id 更新 Leaf 摘要：{msg_id} -> {target_summary_id}")
    
    async def _checkAndCompact(self):
        """检查并执行压缩"""
        if len(self._leafNodes) < self.LEAF_THRESHOLD:
            return
        
        # 收集未浓缩的叶子节点
        uncondensed_leaves = [
            leaf for leaf in self._leafNodes.values()
            if leaf.isSummarized and leaf.summary_parent_id is None
        ]
        
        if len(uncondensed_leaves) >= self.CONDENSED_THRESHOLD:
            await self._createCondensedSummary(uncondensed_leaves)
    
    async def _createCondensedSummary(
        self,
        nodes: List[SummaryNode],
    ) -> Optional[SummaryNode]:
        """
        创建浓缩节点
        
        Args:
            nodes: 要浓缩的节点列表
        
        Returns:
            新创建的浓缩节点
        """
        if not nodes:
            return None
        
        # 计算新级别
        first_node = nodes[0]
        newLevel = first_node.level + 1
        if newLevel > self.MAX_CONDENSED_LEVEL:
            return None
        
        # 生成浓缩内容（使用统一的摘要方法）
        condensedContent = await self._generateCondensedSummary(nodes)
        
        # 创建 SummaryNode（内存缓存）
        nodeUuid = shortuuid.uuid()
        summaryId = f"summ_{nodeUuid}"
        
        # 浓缩节点的 thingId 默认为 None
        # 只有外部模式时，外部调用者传入 thing_id 才会有值
        # 不会自动生成 thing_id
        condensedNode = SummaryNode(
            msgId=nodeUuid,
            summaryId=summaryId,
            thingId=None,  # 默认为 None，不自动生成
            level=newLevel,
            kind="condensed",
            content=condensedContent,
            isSummarized=True,
            messageIds=[node.msgId for node in nodes],
        )
        self._condensedNodes.append(condensedNode)
        
        # 创建对应的 Msg 并添加到窗口缓存
        condensed_msg = ASMsg(
            name="system",
            content=condensedContent,
            role="system",
            metadata={
                "summary_id": summaryId,
                "thing_id": None,  # 默认为 None
                "summary_level": newLevel,
                "summary_kind": "condensed",
            }
        )
        
        # 添加到窗口缓存，标记为浓缩节点
        await self.addMessage(
            condensed_msg,
            type_mark=MemoryMark.SUMMARY_CONDENSED,
            thing_id=condensedNode.thingId,
            summary_id=summaryId,
            summary_level=newLevel,
            metadata={
                "summary_id": summaryId,
                "thing_id": condensedNode.thingId,
                "summary_level": newLevel,
                "summary_kind": "condensed",
                "message_ids": [node.msgId for node in nodes],
                "span_start_msg_id": nodes[0].msgId if nodes else None,
                "span_end_msg_id": nodes[-1].msgId if nodes else None,
            },
        )
        
        # 更新被浓缩的节点：内存和数据库都要更新
        for node in nodes:
            # 更新内存
            node.summary_parent_id = summaryId
            
            # 更新数据库中的 summary_parent_id
            try:
                self._lossless_store.update_message_summary_parent(
                    msg_id=node.msgId,
                    summary_parent_id=summaryId,
                )
            except Exception as e:
                print(f"  [Error] 更新数据库 summary_parent_id 失败：{e}")
        
        return condensedNode
    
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
        active_context = await self.currentActiveContext(system_prompt, budget)
        return active_context.messages
    
    async def cleanup(self, max_raw_messages: Optional[int] = None):
        """
        手动触发清理
        
        Args:
            max_raw_messages: 保留的最大普通消息数
        """
        await self._memory.trigger_cleanup(max_raw_messages=max_raw_messages)
    
    async def checkAndCompact(self):
        """
        手动触发浓缩检查（外部模式专用）
        
        在外部模式下，当外部完成摘要生成后，可以调用此方法手动触发浓缩检查。
        内部模式下此方法自动调用，无需手动调用。
        """
        await self._checkAndCompact()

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