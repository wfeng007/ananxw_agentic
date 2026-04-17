#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ContextManagementPolicy - 上下文管理策略

基于 Mnesis 的 CompactionEngine 设计，包含所有策略判断 + 压缩执行逻辑。
阈值参数作为实例属性，类常量提供默认值。

职责：
- 叶子摘要策略：检查未摘要消息数量，达到阈值自动创建叶子摘要
- 浓缩压缩策略：检查 token 预算和未浓缩叶子节点，达到阈值触发浓缩
- 清理策略：维护 Memory 窗口，清理被覆盖的消息和摘要节点
"""

import asyncio
import logging
from typing import Any, Optional, Dict

logger = logging.getLogger(__name__)


class ContextManagementPolicy:
    """
    上下文管理策略
    
    职责：
    - 阈值判断 (Soft/Hard)
    - 压缩决策（叶子摘要和浓缩压缩）
    - 压缩执行（调用 Engine 层方法）
    - 清理策略（维护 Memory 窗口）
    - 提供统一接口：check_and_trigger_compact()
    
    阈值参数作为实例属性，类常量提供默认值
    """
    
    # ========== 阈值参数默认值 (类常量) ==========
    
    DEFAULT_BUDGET = 100000  # Token 预算
    DEFAULT_SOFT_THRESHOLD_RATIO = 0.6  # Soft threshold (60%)
    DEFAULT_HARD_THRESHOLD_RATIO = 1.0  # Hard threshold (100%)
    
    DEFAULT_LEAF_SUMMARY_THRESHOLD = 8  # 未摘要消息达到 8 条触发叶子摘要
    DEFAULT_CONDENSATION_THRESHOLD = 5  # 未浓缩叶子节点达到 5 个触发浓缩
    
    DEFAULT_MAX_RAW_MESSAGES = 50  # 最大原始消息数
    DEFAULT_MIN_RAW_MESSAGES = 10  # 最小保留原始消息数
    DEFAULT_PROTECTED_RAW_MESSAGES = 8  # 保护的最近原始消息数（短期记忆）
    
    DEFAULT_MAX_COMPACTION_ROUNDS = 3  # 最大压缩轮次
    
    DEFAULT_MONITORING_INTERVAL = 60.0  # 监控间隔 (秒)
    DEFAULT_ENABLE_MONITORING = True  # 是否启用监控
    
    # ========== 初始化 ==========
    
    def __init__(
        self,
        engine: Any,
        # 可选参数，覆盖默认值
        budget: Optional[int] = None,
        soft_threshold_ratio: Optional[float] = None,
        hard_threshold_ratio: Optional[float] = None,
        leaf_summary_threshold: Optional[int] = None,
        condensation_threshold: Optional[int] = None,
        max_raw_messages: Optional[int] = None,
        min_raw_messages: Optional[int] = None,
        protected_raw_messages: Optional[int] = None,
        max_compaction_rounds: Optional[int] = None,
        monitoring_interval: Optional[float] = None,
        enable_monitoring: Optional[bool] = None,
    ):
        """
        初始化策略
        
        Args:
            engine: LcmContextEngine 实例
            **kwargs: 可选参数，覆盖默认值
        """
        self.engine = engine
        
        # 实例属性（使用传入值或默认值）
        self.budget = budget if budget is not None else self.DEFAULT_BUDGET
        self.soft_threshold_ratio = soft_threshold_ratio if soft_threshold_ratio is not None else self.DEFAULT_SOFT_THRESHOLD_RATIO
        self.hard_threshold_ratio = hard_threshold_ratio if hard_threshold_ratio is not None else self.DEFAULT_HARD_THRESHOLD_RATIO
        
        self.leaf_summary_threshold = leaf_summary_threshold if leaf_summary_threshold is not None else self.DEFAULT_LEAF_SUMMARY_THRESHOLD
        self.condensation_threshold = condensation_threshold if condensation_threshold is not None else self.DEFAULT_CONDENSATION_THRESHOLD
        
        self.max_raw_messages = max_raw_messages if max_raw_messages is not None else self.DEFAULT_MAX_RAW_MESSAGES
        self.min_raw_messages = min_raw_messages if min_raw_messages is not None else self.DEFAULT_MIN_RAW_MESSAGES
        self.protected_raw_messages = protected_raw_messages if protected_raw_messages is not None else self.DEFAULT_PROTECTED_RAW_MESSAGES
        
        self.max_compaction_rounds = max_compaction_rounds if max_compaction_rounds is not None else self.DEFAULT_MAX_COMPACTION_ROUNDS
        
        self.monitoring_interval = monitoring_interval if monitoring_interval is not None else self.DEFAULT_MONITORING_INTERVAL
        self.enable_monitoring = enable_monitoring if enable_monitoring is not None else self.DEFAULT_ENABLE_MONITORING
        
        # 任务管理（单一任务锁）
        self._pending_task: Optional[asyncio.Task] = None
        
        logger.info(
            f"ContextManagementPolicy initialized with budget={self.budget}, "
            f"soft_threshold={self.soft_threshold_ratio}, hard_threshold={self.hard_threshold_ratio}"
        )
    
    # ========== 统一接口 ==========
    
    def check_and_trigger_compact(self) -> bool:
        """
        检查并触发压缩（统一入口，非阻塞）
        
        根据 Engine 的 _external_leaf_mark 属性自动判断模式：
        
        1. **内部模式**（_external_leaf_mark is None）：
           - 创建压缩任务，在任务中统一处理叶子摘要和浓缩节点
        
        2. **外部模式**（_external_leaf_mark 不为 None）：
           - 总是创建压缩任务（处理占位符和浓缩节点）
           - 不检查 token 预算
        
        Returns:
            bool: 是否触发了压缩（或已有任务在运行）
        """
        # 检查是否已有任务在运行
        if self._pending_task and not self._pending_task.done():
            logger.debug("Compaction already in progress, skipping")
            return True  # 已有任务在运行
        
        # 检查是否需要压缩：
        # 1. 内部模式：总是需要检查（叶子摘要或浓缩节点）
        # 2. 外部模式：总是需要检查（占位符或浓缩节点）
        is_internal_mode = self.engine._external_leaf_mark is None
        
        # 内部模式：总是触发
        # 外部模式：也总是触发（因为可能有占位符需要处理）
        should_compact = True
        
        if not should_compact:
            return False
        
        # 创建压缩任务（统一在 _run_compaction_inner 中处理）
        logger.info("Starting compaction task")
        self._pending_task = asyncio.create_task(
            self._run_compaction_inner()
        )
        
        return True
    
    async def check_and_wait_for_compact(self) -> bool:
        """
        检查 Hard threshold 并同步等待压缩（阻塞）
        
        内部逻辑:
        1. 获取当前 token 数
        2. 判断是否达到 Hard threshold (100%)
        3. 如果未达到 → 返回 False
        4. 如果已达到：
           - 已有任务 → 等待完成
           - 无任务 → 触发压缩并等待完成
        
        Returns:
            bool: 是否触发了压缩
        """
        # 获取当前状态
        stats = await self.engine._memory.get_stats()
        current_tokens = stats.get('total_token_count', 0)
        
        # 只检查 Hard threshold
        if not self._should_hard_compact(current_tokens):
            return False
        
        logger.warning(f"Hard threshold reached: {current_tokens} >= {int(self.budget * self.hard_threshold_ratio)}")
        
        # 检查是否已有任务在运行
        if self._pending_task and not self._pending_task.done():
            logger.info("Compaction already in progress, waiting...")
            await self.wait_for_pending()
            return True
        
        # 创建压缩任务并等待
        logger.info("Starting compaction task and waiting...")
        self._pending_task = asyncio.create_task(
            self._run_compaction_inner()
        )
        await self.wait_for_pending()
        
        return True
    
    async def wait_for_pending(self) -> None:
        """
        等待压缩任务完成
        
        如果无任务或任务已完成，立即返回
        """
        task = self._pending_task
        if task is not None and not task.done():
            try:
                await task
            except Exception as exc:
                logger.exception(f"Compaction failed: {exc}")
            finally:
                self._pending_task = None
    
    @property
    def compaction_in_progress(self) -> bool:
        """查询是否有压缩正在进行"""
        return (
            self._pending_task is not None and 
            not self._pending_task.done()
        )
    
    # ========== 阈值判断 ==========
    
    def _should_soft_compact(self, current_tokens: int) -> bool:
        """判断是否应该 Soft 压缩"""
        threshold = int(self.budget * self.soft_threshold_ratio)
        return current_tokens >= threshold
    
    def _should_hard_compact(self, current_tokens: int) -> bool:
        """判断是否应该 Hard 压缩"""
        threshold = int(self.budget * self.hard_threshold_ratio)
        return current_tokens >= threshold
    
    # ========== 压缩触发 ==========
    
    async def _trigger_compaction(self, blocking: bool = False) -> bool:
        """
        触发压缩
        
        Args:
            blocking: 是否阻塞等待
        
        Returns:
            bool: 是否触发
        """
        # 检查是否已有任务在运行
        runtime = self.engine._runtime
        if runtime._pending_task:
            if blocking:
                logger.info("Compaction already in progress, waiting...")
                await runtime.wait_for_pending()
                return True
            else:
                logger.debug("Compaction already in progress, skipping")
                return False  # 已有任务在运行
        
        # 创建压缩任务
        logger.info("Starting compaction task")
        runtime._pending_task = asyncio.create_task(
            self._run_compaction_inner()
        )
        
        if blocking:
            await runtime.wait_for_pending()
        
        return True
    
    # ========== 压缩执行 ==========
    
    async def _run_compaction_inner(self):
        """
        执行压缩的实际逻辑（统一入口）
        
        压缩策略（分层处理）：
        
        第一层：叶子摘要（内部模式，多轮循环）
          - 查询未摘要消息数量
          - 如果达到阈值，创建叶子摘要
          - 循环直到未摘要消息不足
        
        第二层：浓缩节点（多轮循环）
          - 查询未浓缩叶子节点
          - 如果达到阈值，创建浓缩节点
          - 循环直到未浓缩叶子不足或达到预算目标
        
        清理策略：
        - 保留最近 protected_raw_messages 条消息（短期记忆）
        - 清理被覆盖的普通消息和摘要节点（在 Engine 层方法中完成）
        """
        logger.info("Starting compaction inner logic")
        
        try:
            # 获取统计信息
            stats = await self.engine._memory.get_stats()
            logger.info(f"Compaction stats: {stats}")
            
            # 1. 从 Memory 获取最远期消息 ID，确定压缩范围
            oldest_message_id = self.engine._memory.get_oldest_message_id()
            logger.info(f"Oldest message in Memory: {oldest_message_id}")
            
            # ========== 第一层：叶子摘要（多轮循环） ==========
            logger.info("Starting leaf summary phase")
            
            for leaf_round in range(self.max_compaction_rounds):
                leaf_created = False
                
                # 内部模式：自动检测未摘要消息并创建叶子
                is_internal_mode = self.engine._external_leaf_mark is None
                if is_internal_mode:
                    # 查询未摘要消息数量
                    total_count = self.engine._lossless_store.count_unsummarized_messages()
                    
                    # 判断是否需要创建叶子摘要
                    if total_count > self.engine._messages_per_leaf + self.protected_raw_messages:
                        # 查询具体消息列表（已按 sequence_id 排序）
                        unsummarized_msgs = self.engine._lossless_store.get_unsummarized_messages(
                            limit=self.engine._messages_per_leaf
                        )
                        
                        if unsummarized_msgs:
                            # 提取消息 ID（由远到近）
                            message_ids = [msg['id'] for msg in unsummarized_msgs]
                            
                            # 调用 Engine 层方法创建叶子摘要
                            await self.engine._compact_to_leaf(message_ids)
                            
                            logger.info(f"[叶子摘要 Round {leaf_round + 1}] 创建叶子摘要 (包含 {len(message_ids)} 条消息)")
                            leaf_created = True
                        else:
                            logger.debug(f"[叶子摘要 Round {leaf_round + 1}] 没有未摘要消息")
                    else:
                        logger.debug(f"[叶子摘要 Round {leaf_round + 1}] 未摘要消息数量不足 (total={total_count})")
                
                # 外部模式：查询占位符并更新生成摘要
                else:
                    # 查询外部模式的叶子节点（使用外部配置的 mark）
                    external_leaf_mark = self.engine._external_leaf_mark
                    logger.debug(f"外部模式：查询 mark={external_leaf_mark} 的叶子节点")
                    
                    if external_leaf_mark:
                        leaf_msgs = await self.engine._memory.get_messages_by_type_mark(external_leaf_mark)
                        logger.debug(f"查询到 {len(leaf_msgs)} 个外部模式叶子节点")
                    else:
                        leaf_msgs = []
                        logger.debug("external_leaf_mark 为 None")
                    
                    # 找到第一个未生成摘要的占位符
                    placeholder_msg = None
                    for msg in leaf_msgs:
                        metadata = msg.metadata or {}
                        # 占位符特征：content 为空
                        logger.debug(f"检查占位符：content 长度={len(msg.content)}, metadata keys={metadata.keys()}")
                        if not msg.content.strip():
                            placeholder_msg = msg
                            logger.debug(f"找到占位符：{msg.id}")
                            break
                    
                    if placeholder_msg:
                        # 从占位符的 metadata 中获取 message_ids
                        placeholder_metadata = placeholder_msg.metadata or {}
                        message_ids = placeholder_metadata.get('covered_message_ids', [])
                        logger.debug(f"占位符 message_ids: {message_ids}")
                        
                        if message_ids:
                            # 调用 Engine 层方法更新占位符生成摘要
                            await self.engine._compact_to_leaf(
                                message_ids=message_ids,
                                existing_leaf_summary_id=placeholder_metadata.get('summary_id'),
                            )
                            
                            logger.info(f"[叶子摘要 Round {leaf_round + 1}] 更新占位符生成摘要 (包含 {len(message_ids)} 条消息)")
                            leaf_created = True
                        else:
                            logger.debug(f"[叶子摘要 Round {leaf_round + 1}] 占位符没有关联的消息 ID")
                    else:
                        logger.debug(f"[叶子摘要 Round {leaf_round + 1}] 没有未处理的占位符")
                
                # 如果没有创建叶子摘要，退出循环
                if not leaf_created:
                    break
            else:
                logger.info(f"Leaf summary phase completed after {self.max_compaction_rounds} rounds")
            
            # ========== 第二层：浓缩节点（多轮循环） ==========
            logger.info("Starting condensation phase")
            
            for condense_round in range(self.max_compaction_rounds):
                # 查询未浓缩叶子节点
                uncondensed_leaves = await self._get_uncondensed_leaves()
                
                if len(uncondensed_leaves) >= self.condensation_threshold:
                    logger.info(f"[浓缩 Round {condense_round + 1}] 触发浓缩 ({len(uncondensed_leaves)} 个未浓缩叶子)")
                    await self._create_condensed_summary(uncondensed_leaves)
                else:
                    logger.debug(f"[浓缩 Round {condense_round + 1}] 未浓缩叶子数量不足 ({len(uncondensed_leaves)} < {self.condensation_threshold})")
                    break  # 没有更多可浓缩的
                
                # 检查是否已低于预算
                stats = await self.engine._memory.get_stats()
                current_tokens = stats.get('total_token_count', 0)
                
                if current_tokens < int(self.budget * self.soft_threshold_ratio):
                    logger.info(f"Condensation completed after {condense_round + 1} rounds, tokens={current_tokens}")
                    break
            else:
                logger.info(f"Condensation phase completed after {self.max_compaction_rounds} rounds")
            
            logger.info("Compaction completed successfully")
            
        except Exception as e:
            logger.exception(f"Compaction failed: {e}")
            raise
    
    async def _get_uncondensed_leaves(self):
        """
        获取未浓缩的叶子节点（从 Database 获取，按 sequence_id 排序）
        
        浓缩策略：从最远端（最旧）的叶子节点开始浓缩
        
        Returns:
            未浓缩叶子节点的数据列表（从 Database 查询结果）
        """
        # 从 Database 获取所有消息数据
        all_messages_data = self.engine._lossless_store.get_all_messages()
        
        # 筛选未浓缩的叶子节点
        # 条件：
        # 1. type_mark 是叶子节点标记
        # 2. 有 summary_id
        # 3. 没有 summary_parent_id（未被上层浓缩）
        # 4. content 不为空（已生成摘要内容）
        uncondensed = []
        for msg_data in all_messages_data:
            type_mark = msg_data.get('type_mark')
            
            # 检查是否是叶子节点（通过 type_mark 判断）
            is_leaf = (
                type_mark == self.engine._external_leaf_mark  # 外部模式
                or type_mark == 'SUMMARY_LEAF'  # 内部模式
            )
            
            # 检查其他条件
            if (is_leaf and 
                msg_data.get('summary_id') and 
                not msg_data.get('summary_parent_id') and
                msg_data.get('content')):
                uncondensed.append(msg_data)
        
        # 按 sequence_id 排序（从最旧到最新）
        uncondensed.sort(key=lambda x: x['sequence_id'])
        
        logger.debug(f"Found {len(uncondensed)} uncondensed leaves from Database (sorted by sequence_id)")
        
        return uncondensed
    
    async def _create_condensed_summary(self, nodes):
        """
        创建浓缩摘要
        
        策略：从最远端（最旧）的叶子节点开始浓缩
        只浓缩达到阈值的最旧节点，保留较新的节点
        
        Args:
            nodes: 按 sequence_id 排序的未浓缩叶子节点数据列表（从 Database 查询结果）
        """
        # 只浓缩最旧的节点（达到阈值即可）
        # 例如：threshold=2, nodes=[最旧，旧，新，最新] → 只浓缩 [最旧，旧]
        nodes_to_condense = nodes[:self.condensation_threshold]
        
        logger.info(f"Found {len(nodes)} uncondensed leaves, triggering compaction")
        logger.info(f"  Condensation threshold: {self.condensation_threshold}")
        logger.info(f"  Will condense oldest {len(nodes_to_condense)} leaves")
        
        # 触发 Engine 的压缩方法，并传递要浓缩的节点
        # Engine 会：
        # 1. 浓缩 Policy 指定的节点（纯功能性操作）
        # 2. 创建浓缩节点
        # 3. 更新被浓缩节点的 summary_parent_id
        # 4. 同步更新 Database 和 Memory
        # 5. 清理被浓缩的低层摘要节点（叶子节点或浓缩节点）
        await self.engine._compact_to_condensed(nodes_to_condense)
    
    async def _cleanup_memory(self):
        """
        清理内存中的旧消息（ActiveContext 窗口维护）
        
        清理策略：
        1. 清理被摘要覆盖的普通消息（叶子节点覆盖的 msg）
        2. 清理被浓缩节点覆盖的低层节点
        3. 保护最近 N 条原始消息（短期记忆）
        4. 基于 token 预算的清理
        """
        logger.info("Starting memory cleanup")
        
        try:
            # 获取所有消息
            all_messages = await self.engine._memory.get_memory()
            
            # 1. 收集所有摘要节点的覆盖关系
            covered_msg_ids = set()
            
            for msg in all_messages:
                metadata = getattr(msg, 'metadata', {}) or {}
                
                # 跳过普通消息
                if not metadata.get('summary_id'):
                    continue
                
                # 这是摘要节点（叶子或浓缩）
                summary_id = metadata.get('summary_id')
                type_mark = getattr(msg, 'type_mark', None)
                
                # 判断是否是叶子节点（通过 type_mark）
                is_leaf = (
                    type_mark == self.engine._external_leaf_mark  # 外部模式
                    or type_mark == 'SUMMARY_LEAF'  # 内部模式
                )
                
                if is_leaf:
                    # 叶子节点：检查 content 是否为空
                    # content 为空表示是占位符，还未生成摘要，不算真正的摘要节点
                    if not msg.content:
                        continue
                    
                    # 叶子节点：获取其覆盖的普通消息 ID
                    covered_ids = metadata.get('covered_message_ids')
                    if covered_ids:
                        covered_msg_ids.update(covered_ids)
                    
                    # 或者从 span 计算
                    span_start = metadata.get('span_start_msg_id')
                    span_end = metadata.get('span_end_msg_id')
                    if span_start and span_end and not covered_ids:
                        # 需要从数据库中查询这个范围内的所有 msg_id
                        # 暂时简化处理：只清理有 covered_message_ids 的
                        pass
                
                elif summary_kind == 'condensed':
                    # 浓缩节点：获取其覆盖的叶子节点 ID
                    message_ids = metadata.get('message_ids')
                    if message_ids:
                        covered_msg_ids.update(message_ids)
            
            # 2. 保护最近 N 条原始消息（短期记忆）
            raw_messages = [
                msg for msg in all_messages 
                if not (getattr(msg, 'metadata', {}) or {}).get('summary_id')
            ]
            
            # 按时间排序，保护最近的 N 条
            # 注意：这里假设消息按时间顺序添加
            protected_count = min(len(raw_messages), self.protected_raw_messages)
            protected_ids = set()
            if protected_count > 0:
                # 取最近的消息
                for msg in raw_messages[-protected_count:]:
                    protected_ids.add(msg.id)
            
            # 3. 计算要删除的消息 ID
            # 规则：被覆盖 + 不在保护范围内
            to_delete_ids = []
            for msg_id in covered_msg_ids:
                if msg_id not in protected_ids:
                    to_delete_ids.append(msg_id)
            
            if to_delete_ids:
                logger.info(f"Cleaning up {len(to_delete_ids)} covered messages")
                await self.engine._memory.delete(to_delete_ids)
            
            # 4. 如果仍然超过 token 预算，继续清理最旧的普通消息
            stats = await self.engine._memory.get_stats()
            current_tokens = stats.get('total_token_count', 0)
            
            if current_tokens > int(self.budget * self.soft_threshold_ratio):
                logger.warning(f"Still above soft threshold after cleanup, removing oldest messages")
                
                # 获取剩余的普通消息
                remaining_raw = await self.engine._memory.get_memory()
                remaining_raw = [
                    msg for msg in remaining_raw
                    if not (getattr(msg, 'metadata', {}) or {}).get('summary_id')
                    and msg.id not in protected_ids
                ]
                
                # 按时间排序，删除最旧的
                # 简化：假设列表已按时间排序
                to_delete_more = []
                for msg in remaining_raw:
                    if msg.id in protected_ids:
                        continue
                    
                    to_delete_more.append(msg.id)
                    
                    # 重新计算 token
                    stats = await self.engine._memory.get_stats()
                    current_tokens = stats.get('total_token_count', 0)
                    
                    if current_tokens < int(self.budget * self.soft_threshold_ratio):
                        break
                
                if to_delete_more:
                    logger.info(f"Removing {len(to_delete_more)} oldest messages to meet budget")
                    await self.engine._memory.delete(to_delete_more)
            
            logger.info(f"Memory cleanup completed")
            
        except Exception as e:
            logger.exception(f"Memory cleanup failed: {e}")
