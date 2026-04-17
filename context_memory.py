#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LcmPandasMemory - 基于 Pandas DataFrame 的 LCM 内存实现

直接继承 MemoryBase，使用 Pandas 作为内存缓存后端，
提供高效的查询和操作能力。
"""

import asyncio
import json
from datetime import datetime
from typing import List, Optional, Dict, Any
import pandas as pd

from agentscope.memory import MemoryBase
from agentscope.message import Msg as ASMsg

from context_model_store import MemoryMark


# ============================================================================
# DataFrame Schema 定义
# ============================================================================

MEMORY_COLUMNS = [
    'id',                # str: 消息/摘要 ID
    'sequence_id',       # int: 序列号（自增）
    'type_mark',         # str: 类型标记 (SUMMARY_LEAF, SUMMARY_CONDENSED, None)
    'thing_id',          # str: Thing ID
    'summary_id',        # str: 摘要 ID
    'summary_parent_id', # str: 父摘要 ID
    'summary_level',     # int: 摘要层级 (1=L1, 2=L2, 3=L3)
    'role',              # str: 角色 (user, assistant, system)
    'content',           # str: 内容
    'created_at',        # datetime: 创建时间
    'token_count',       # int: token 数量
    'metadata',          # str: JSON 元数据
    'ordinal',           # int: 在 context 中的序号
]


class LcmPandasMemory(MemoryBase):
    """
    基于 Pandas DataFrame 的 LCM 内存实现
    
    特性:
    - 直接继承 MemoryBase，兼容现有接口
    - 使用 Pandas DataFrame 作为内存缓存
    - 提供 LCM 特定的查询方法
    - 纯内存缓存组件，不依赖持久化存储
    """
    
    def __init__(self):
        """
        初始化 LcmPandasMemory
        
        纯内存缓存，不依赖任何外部存储。
        数据同步由 ContextEngine 负责协调。
        """
        super().__init__()
        # 创建空的 DataFrame，但指定数据类型以避免 FutureWarning
        self._df = pd.DataFrame({
            'id': pd.Series(dtype='str'),
            'sequence_id': pd.Series(dtype='int64'),
            'type_mark': pd.Series(dtype='object'),
            'thing_id': pd.Series(dtype='object'),
            'summary_id': pd.Series(dtype='object'),
            'summary_parent_id': pd.Series(dtype='object'),
            'summary_level': pd.Series(dtype='float64'),  # 可以为 None
            'role': pd.Series(dtype='str'),
            'content': pd.Series(dtype='str'),
            'created_at': pd.Series(dtype='datetime64[ns]'),
            'token_count': pd.Series(dtype='int64'),
            'metadata': pd.Series(dtype='object'),
            'ordinal': pd.Series(dtype='float64'),  # 可以为 None
        })
        self._lock = asyncio.Lock()
        self._next_sequence_id = 0
    
    # ========================================================================
    # MemoryBase 抽象方法实现
    # ========================================================================
    
    async def add(
        self,
        memories: ASMsg | List[ASMsg],
        marks: str | List[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Add message(s) into the memory storage.
        
        Args:
            memories: 单条消息或消息列表
            marks: 消息标记（用于分类）
            **kwargs: 额外参数（metadata 等）
        """
        async with self._lock:
            # 标准化为列表
            msg_list = memories if isinstance(memories, list) else [memories]
            mark_list = marks if isinstance(marks, list) else [marks] * len(msg_list)
            
            # 获取 metadata
            metadata = kwargs.get('metadata', {})
            
            # 收集所有新行
            new_rows = []
            for msg, mark in zip(msg_list, mark_list):
                new_rows.append({
                    'id': msg.id,
                    'sequence_id': self._next_sequence_id,
                    'type_mark': mark,
                    'thing_id': kwargs.get('thing_id'),
                    'summary_id': kwargs.get('summary_id'),
                    'summary_parent_id': kwargs.get('summary_parent_id'),
                    'summary_level': kwargs.get('summary_level'),
                    'role': msg.role,
                    'content': msg.content,
                    'created_at': datetime.now(),
                    'token_count': kwargs.get('token_count', 0),
                    'metadata': json.dumps(metadata) if metadata else None,
                    'ordinal': None,
                })
                self._next_sequence_id += 1
            
            # 一次性拼接所有新行
            if new_rows:
                # 创建与 _df 相同 dtype 的 DataFrame，避免 FutureWarning
                new_df = pd.DataFrame(new_rows, columns=self._df.columns)
                # 确保每列的 dtype 与 _df 一致
                for col in self._df.columns:
                    if new_df[col].dtype != self._df[col].dtype:
                        new_df[col] = new_df[col].astype(self._df[col].dtype)
                self._df = pd.concat([self._df, new_df], ignore_index=True, copy=False)
    
    async def delete(self, msg_ids: List[str], **kwargs: Any) -> int:
        """
        Remove message(s) from the storage by their IDs.
        
        Args:
            msg_ids: 要删除的消息 ID 列表
        
        Returns:
            删除的消息数量
        """
        async with self._lock:
            # 筛选要删除的行
            mask = ~self._df['id'].isin(msg_ids)
            deleted_count = len(self._df) - mask.sum()
            
            # 删除
            self._df = self._df[mask]
            
            return deleted_count
    
    async def get_memory(
        self,
        mark: str | None = None,
        exclude_mark: str | None = None,
        prepend_summary: bool = True,
        **kwargs: Any,
    ) -> List[ASMsg]:
        """
        Get the messages from the memory by mark.
        
        Args:
            mark: 要获取的标记，None 表示获取所有
            exclude_mark: 要排除的标记
            prepend_summary: 是否在开头添加压缩摘要
            **kwargs: 额外参数
        
        Returns:
            消息列表
        """
        async with self._lock:
            df = self._df
            
            # 筛选
            if mark is not None:
                df = df[df['type_mark'] == mark]
            
            if exclude_mark is not None:
                df = df[df['type_mark'] != exclude_mark]
            
            # 转换为 Msg 列表
            messages = [self._row_to_msg(row) for _, row in df.iterrows()]
            
            # 添加压缩摘要
            if prepend_summary and hasattr(self, '_compressed_summary') and self._compressed_summary:
                summary_msg = ASMsg(
                    name="system",
                    content=self._compressed_summary,
                    role="system"
                )
                messages.insert(0, summary_msg)
            
            return messages
    
    async def size(self) -> int:
        """Get the number of messages in the storage."""
        async with self._lock:
            return len(self._df)
    
    async def clear(self) -> None:
        """Clear the memory content."""
        async with self._lock:
            self._df = pd.DataFrame(columns=MEMORY_COLUMNS)
            self._next_sequence_id = 0
    
    async def delete_by_mark(
        self,
        mark: str | List[str],
        *args: Any,
        **kwargs: Any,
    ) -> int:
        """Remove messages from the memory by their marks."""
        async with self._lock:
            marks = mark if isinstance(mark, list) else [mark]
            mask = ~self._df['type_mark'].isin(marks)
            deleted_count = len(self._df) - mask.sum()
            
            self._df = self._df[mask]
            
            return deleted_count
    
    async def update_messages_mark(
        self,
        new_mark: str | None,
        old_mark: str | None = None,
        msg_ids: List[str] | None = None,
    ) -> int:
        """Update marks of messages in the storage."""
        async with self._lock:
            # 构建筛选条件
            if msg_ids is not None:
                mask = self._df['id'].isin(msg_ids)
            elif old_mark is not None:
                mask = self._df['type_mark'] == old_mark
            else:
                mask = pd.Series([True] * len(self._df))
            
            # 更新
            self._df.loc[mask, 'type_mark'] = new_mark
            
            return mask.sum()
    
    async def update_message_summary_parent(
        self,
        msg_id: str,
        summary_parent_id: Optional[str],
    ) -> None:
        """
        更新单条消息的 summary_parent_id
        
        Args:
            msg_id: 消息 ID
            summary_parent_id: 新的 summary_parent_id
        """
        async with self._lock:
            mask = self._df['id'] == msg_id
            if mask.any():
                self._df.loc[mask, 'summary_parent_id'] = summary_parent_id
    
    async def update_compressed_summary(self, summary: str) -> None:
        """Update the compressed summary of the memory."""
        self._compressed_summary = summary
    
    # ========================================================================
    # LCM 特定方法
    # ========================================================================
    
    async def get_messages_by_ids(self, msg_ids: List[str]) -> List[ASMsg]:
        """
        根据 ID 列表获取消息
        
        Args:
            msg_ids: 消息 ID 列表
        
        Returns:
            消息列表（按 ID 顺序返回，不存在的 ID 会被跳过）
        """
        async with self._lock:
            mask = self._df['id'].isin(msg_ids)
            result = self._df[mask]
            
            # 按给定的 ID 顺序排序
            id_to_row = {row['id']: row for _, row in result.iterrows()}
            messages = []
            for msg_id in msg_ids:
                if msg_id in id_to_row:
                    messages.append(self._row_to_msg(id_to_row[msg_id]))
            
            return messages
    
    async def get_unsummarized_messages(self, limit: int = 8) -> List[ASMsg]:
        """
        获取未摘要的普通消息
        
        筛选条件：
        - type_mark IS NULL（普通消息）
        - summary_parent_id IS NULL（没有被 leaf 覆盖）
        
        Args:
            limit: 最大返回数量，默认 8 条
        
        Returns:
            消息列表
        """
        async with self._lock:
            # 筛选
            mask = (
                self._df['type_mark'].isna() & 
                self._df['summary_parent_id'].isna()
            )
            result = self._df[mask].sort_values('sequence_id').head(limit)
            
            return [self._row_to_msg(row) for _, row in result.iterrows()]
    
    async def get_messages_by_summary_level(
        self,
        min_level: int = 1,
        max_level: int = 3,
    ) -> List[ASMsg]:
        """
        获取指定摘要层级的消息
        
        Args:
            min_level: 最小层级
            max_level: 最大层级
        
        Returns:
            消息列表
        """
        async with self._lock:
            # 筛选
            mask = (
                self._df['summary_level'].notna() &
                (self._df['summary_level'] >= min_level) &
                (self._df['summary_level'] <= max_level)
            )
            result = self._df[mask].sort_values(['summary_level', 'sequence_id'])
            
            return [self._row_to_msg(row) for _, row in result.iterrows()]
    
    async def get_messages_by_type_mark(self, type_mark: str) -> List[ASMsg]:
        """
        根据 type_mark 获取消息
        
        Args:
            type_mark: 消息类型标记
        
        Returns:
            消息列表
        """
        async with self._lock:
            # 筛选
            mask = self._df['type_mark'] == type_mark
            result = self._df[mask].sort_values('sequence_id')
            
            return [self._row_to_msg(row) for _, row in result.iterrows()]
    
    async def get_leaf_nodes(self) -> List[ASMsg]:
        """
        获取所有叶子节点
        
        Returns:
            叶子节点消息列表
        """
        return await self.get_messages_by_type_mark(MemoryMark.SUMMARY_LEAF)
    
    async def get_condensed_nodes(self) -> List[ASMsg]:
        """
        获取所有浓缩节点
        
        Returns:
            浓缩节点消息列表
        """
        return await self.get_messages_by_type_mark(MemoryMark.SUMMARY_CONDENSED)
    
    async def replace_range_with_summary(
        self,
        start_ordinal: int,
        end_ordinal: int,
        summary_msg: ASMsg,
    ) -> None:
        """
        替换指定范围的消息为摘要
        
        Args:
            start_ordinal: 起始序号
            end_ordinal: 结束序号
            summary_msg: 摘要消息
        """
        async with self._lock:
            # 1. 删除范围内的消息
            mask = ~((self._df['ordinal'] >= start_ordinal) & 
                     (self._df['ordinal'] <= end_ordinal))
            self._df = self._df[mask]
            
            # 2. 添加摘要
            summary_row = pd.DataFrame([{
                'id': summary_msg.id,
                'ordinal': start_ordinal,
                'type_mark': MemoryMark.SUMMARY_CONDENSED,
                'summary_level': 2,  # 假设是浓缩摘要
                'content': summary_msg.content,
                'role': summary_msg.role,
                'sequence_id': self._next_sequence_id,
                'created_at': datetime.now(),
            }])
            self._df = pd.concat([self._df, summary_row], ignore_index=True)
            self._next_sequence_id += 1
            
            # 3. 重新排序 ordinal
            self._df = self._df.sort_values('ordinal').reset_index(drop=True)
    
    async def get_context_snapshot(self) -> List[tuple]:
        """
        获取上下文快照
        
        Returns:
            [(item_type, item_id), ...]
        """
        async with self._lock:
            snapshot = []
            for _, row in self._df.sort_values('ordinal').iterrows():
                if row['type_mark'] in [MemoryMark.SUMMARY_LEAF, MemoryMark.SUMMARY_CONDENSED]:
                    snapshot.append(('summary', row['id']))
                else:
                    snapshot.append(('message', row['id']))
            
            return snapshot
    
    def get_stats_sync(self) -> Optional[Dict[str, Any]]:
        """
        获取统计信息（同步版本，用于非 async 上下文）
        
        Returns:
            统计信息字典，如果失败返回 None
        """
        try:
            # 确保 created_at 列是 datetime 类型
            created_at_col = pd.to_datetime(self._df['created_at'], errors='coerce')
            
            # 估算 token 数（简单估算：每条消息 content 长度 / 4）
            total_token_count = sum(
                len(str(content)) // 4 
                for content in self._df['content'].fillna('')
            )
            
            return {
                'total_messages': len(self._df),
                'by_mark': self._df['type_mark'].value_counts().to_dict(),
                'by_level': self._df['summary_level'].value_counts().to_dict(),
                'memory_size_mb': self._df.memory_usage(deep=True).sum() / 1024 / 1024,
                'total_token_count': total_token_count,
                'oldest_message': created_at_col.min() if len(self._df) > 0 else None,
                'newest_message': created_at_col.max() if len(self._df) > 0 else None,
            }
        except Exception as e:
            logger.exception(f"get_stats_sync failed: {e}")
            return None
    
    async def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计信息字典
        """
        async with self._lock:
            # 确保 created_at 列是 datetime 类型
            created_at_col = pd.to_datetime(self._df['created_at'], errors='coerce')
            
            # 估算 token 数（简单估算：每条消息 content 长度 / 4）
            total_token_count = sum(
                len(str(content)) // 4 
                for content in self._df['content'].fillna('')
            )
            
            return {
                'total_messages': len(self._df),
                'by_mark': self._df['type_mark'].value_counts().to_dict(),
                'by_level': self._df['summary_level'].value_counts().to_dict(),
                'memory_size_mb': self._df.memory_usage(deep=True).sum() / 1024 / 1024,
                'total_token_count': total_token_count,
                'oldest_message': created_at_col.min() if len(self._df) > 0 else None,
                'newest_message': created_at_col.max() if len(self._df) > 0 else None,
            }
    
    async def get_all_messages_grouped(self, leaf_mark: Optional[str] = None) -> Dict[str, List[ASMsg]]:
        """
        获取所有消息并按类型分组
        
        Args:
            leaf_mark: 叶子节点的 Mark（可选）
        
        Returns:
            {
                "raw": [...],  # 普通消息
                "leaf": [...],  # 叶子节点
                "condensed": [...]  # 浓缩节点
            }
        """
        async with self._lock:
            result = {
                "raw": [],
                "leaf": [],
                "condensed": [],
            }
            
            for _, row in self._df.iterrows():
                msg = self._row_to_msg(row)
                mark = row['type_mark']
                
                if not mark:
                    result["raw"].append(msg)
                elif leaf_mark is not None and mark == leaf_mark:
                    result["leaf"].append(msg)
                elif mark == MemoryMark.SUMMARY_CONDENSED:
                    result["condensed"].append(msg)
                else:
                    # 其他 mark 也视为 leaf
                    result["leaf"].append(msg)
            
            return result
    
    # ========================================================================
    # 辅助方法
    # ========================================================================
    
    def _row_to_msg(self, row: pd.Series) -> ASMsg:
        """将 DataFrame 行转换为 Msg"""
        import json
        
        # 解析 metadata
        metadata = None
        if row.get('metadata'):
            try:
                metadata = json.loads(row['metadata']) if isinstance(row['metadata'], str) else row['metadata']
            except Exception:
                metadata = {}
        
        # 创建 ASMsg
        msg = ASMsg(
            name=row['role'],
            content=row['content'],
            role=row['role'],
        )
        
        # 设置 metadata
        if metadata:
            msg.metadata = metadata
        
        # 设置其他属性（从 DataFrame 列）
        msg.id = row['id']
        msg.type_mark = row['type_mark']
        msg.thing_id = row.get('thing_id')
        msg.summary_id = row.get('summary_id')
        msg.summary_parent_id = row.get('summary_parent_id')
        msg.summary_level = row.get('summary_level')
        msg.created_at = row.get('created_at')
        
        return msg
    
    async def load_from_data(self, data: List[dict]) -> None:
        """
        从外部数据加载（由 ContextEngine 调用）
        
        Args:
            data: 数据字典列表，每个字典包含 DataFrame 所需的列
        """
        async with self._lock:
            if data:
                self._df = pd.DataFrame(data)
                self._next_sequence_id = self._df['sequence_id'].max() + 1 if len(self._df) > 0 else 0
            else:
                self._df = pd.DataFrame(columns=MEMORY_COLUMNS)
                self._next_sequence_id = 0
    
    def get_oldest_message_id(self) -> Optional[str]:
        """
        获取 Memory 中最远期的消息 ID（按 sequence_id）
        
        Returns:
            最远期消息的 ID，如果 Memory 为空则返回 None
        """
        try:
            if len(self._df) == 0:
                return None
            
            # 按 sequence_id 排序，获取最远期的消息 ID
            oldest_row = self._df.loc[self._df['sequence_id'].idxmin()]
            return oldest_row['id']
        except Exception as e:
            logger.exception(f"get_oldest_message_id failed: {e}")
            return None
    
    async def update_message_content(self, msg_id: str, content: str) -> None:
        """
        更新消息内容
        
        Args:
            msg_id: 消息 ID
            content: 新内容
        """
        async with self._lock:
            mask = self._df['id'] == msg_id
            if not mask.any():
                raise ValueError(f"Message {msg_id} not found")
            self._df.loc[mask, 'content'] = content
    
    async def update_message_metadata(self, msg_id: str, metadata: dict) -> None:
        """
        更新消息 metadata
        
        Args:
            msg_id: 消息 ID
            metadata: 新 metadata
        """
        async with self._lock:
            mask = self._df['id'] == msg_id
            if not mask.any():
                raise ValueError(f"Message {msg_id} not found")
            import json
            self._df.loc[mask, 'metadata'] = json.dumps(metadata)
    
    async def get_messages_range(self, since_id: Optional[str] = None, limit: Optional[int] = None) -> List[ASMsg]:
        """
        获取指定范围的消息（从 Database 查询，用于压缩）
        
        Args:
            since_id: 起始消息 ID（包含），None 表示从头开始
            limit: 最大返回数量，None 表示不限制
        
        Returns:
            消息列表（按 sequence_id 排序，从远到新）
        """
        # 注意：这个方法需要访问 Database，所以需要通过 Engine 调用
        # 这里只提供 Memory 层面的接口，实际查询由 Engine 协调
        raise NotImplementedError("get_messages_range should be called via Engine")
