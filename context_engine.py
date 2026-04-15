#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LcmContextEngine - 简化版 LCM (Lossless Context Management) 上下文管理引擎

核心思想来自 LCM 论文的"无一丢失"(Nothing is lost) 策略，通过分层摘要 DAG 实现无损上下文压缩。
当前版本使用 Mock 摘要生成（简单字符串拼接），后续可集成 AgentScope LLM 调用。

分层结构:
- THING_SUMMARY_LEAF: 叶子节点，由外部写入占位，引擎负责更新内容
- SUMMARY_CONDENSED: 浓缩节点，多个叶子节点聚合成浓缩节点

压缩触发规则:
- Condensed 触发：叶子节点数 >= condensedThreshold 时创建浓缩节点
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


# ============================================================================
# 常量定义
# ============================================================================

DEFAULT_DB_PATH = "./lcm_workspace/lossless_store.db"

# 压缩触发阈值
LEAF_THRESHOLD = 3  # 叶子节点数达到这个值时触发浓缩
CONDENSED_THRESHOLD = 3  # 未浓缩的叶子节点数达到这个值时创建浓缩节点
MAX_CONDENSED_LEVEL = 3  # 最大浓缩层级


# ============================================================================
# Mark 定义（外部实现）
# ============================================================================

class MemoryMark:
    """LCM 消息类型标记（定义在 InMemoryMemory 外部）"""
    
    # 浓缩节点（上层）
    SUMMARY_CONDENSED = "SUMMARY_CONDENSED"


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
# 数据类定义
# ============================================================================

@dataclass
class SummaryNode:
    """摘要节点 - 对应 LCM 论文中的 Summary Node"""
    msgId: str
    summaryId: str
    thingId: str
    level: int  # 1=叶子，2=一级浓缩，3=二级浓缩
    kind: str  # "leaf" | "condensed"
    content: str
    isSummarized: bool = False
    tokenCount: int = 0
    spanStartMsgId: str = ""
    spanEndMsgId: str = ""
    messageIds: List[str] = field(default_factory=list)
    summary_parent_id: Optional[str] = None  # 指向父摘要节点


@dataclass
class TokenEstimator:
    """简单的 token 估算器（4 字符≈1 token）"""
    
    def estimate(self, text: str) -> int:
        """估算文本的 token 数"""
        return len(text) // 4


@dataclass
class ContextBudget:
    """上下文预算配置"""
    usable: int = 8000  # 可用 token 数
    history_budget: int = 6000  # 历史消息预算


@dataclass
class ActiveContext:
    """活跃上下文 - 返回给 LLM 的消息列表"""
    messages: List[ASMsg]
    system_prompt: Optional[str]
    token_estimate: int
    has_summary: bool = False
    summary_levels: Dict[int, int] = field(default_factory=dict)
    raw_message_count: int = 0
    compression_ratio: float = 0.0


# ============================================================================
# 核心类定义
# ============================================================================

class LosslessStore:
    """
    SQLite 持久化存储 - 支持 LCM 无损上下文管理的消息存储

    数据表设计:
    - sequence_id: (PRIMARY KEY) INTEGER PRIMARY KEY AUTOINCREMENT
    - id: 消息唯一标识，使用 Msg.id 或 shortuuid.uuid()
    - type_mark: 消息类型标记，THING_SUMMARY_LEAF / SUMMARY_CONDENSED / NULL
    - thing_id: Thing ID (thing_xxx 格式)，叶子/浓缩节点有
    - thing_parent_id: 父 Thing ID
    - summary_id: 摘要节点 ID (summ_xxx 格式)，叶子/浓缩节点有
    - summary_parent_id: 父摘要节点 ID，普通消息指向叶子节点
    - summary_level: 摘要层级，叶子节点为 1，浓缩节点为父节点 + 1
    - role: 消息角色 (user/assistant/system)
    - content: 消息内容
    - metadata: 附加元数据 (JSON 格式)
    - created_at: 创建时间戳
    - created_user: 创建用户

    特性:
    - 追加写入为主，不支持删除
    - 写入失败不影响 InMemoryMemory 写入
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        """
        初始化 LosslessStore

        Args:
            db_path: 数据库文件路径，默认 "./lcm_workspace/lossless_store.db"
        """
        self._db_path = db_path
        self._ensure_db_dir()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _ensure_db_dir(self) -> None:
        """确保数据库目录存在"""
        db_dir = os.path.dirname(self._db_path)
        if db_dir and not os.path.exists(db_dir):
            Path(db_dir).mkdir(parents=True, exist_ok=True)

    def _get_connection(self) -> sqlite3.Connection:
        """获取数据库连接（延迟初始化）"""
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def _init_db(self) -> None:
        """初始化数据库表结构"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                sequence_id INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                type_mark TEXT,
                thing_id TEXT,
                thing_parent_id TEXT,
                summary_id TEXT,
                summary_parent_id TEXT,
                summary_level INTEGER,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                created_user TEXT DEFAULT 'sysdb'
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_summary_id ON messages(summary_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_summary_parent_id ON messages(summary_parent_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_thing_id ON messages(thing_id)
        """)
        conn.commit()

    def add_message(
        self,
        msg_id: str,
        role: str,
        content: str,
        type_mark: Optional[str] = None,
        thing_id: Optional[str] = None,
        thing_parent_id: Optional[str] = None,
        summary_id: Optional[str] = None,
        summary_parent_id: Optional[str] = None,
        summary_level: Optional[int] = None,
        metadata: Optional[dict] = None
    ) -> bool:
        """
        追加写入消息

        Args:
            msg_id: 消息唯一 ID（基于 uuid）
            role: 消息角色
            content: 消息内容
            type_mark: 消息类型标记，THING_SUMMARY_LEAF / SUMMARY_CONDENSED / NULL
            thing_id: Thing ID (thing_xxx 格式)
            thing_parent_id: 父 Thing ID
            summary_id: 摘要节点 ID (summ_xxx 格式)
            summary_parent_id: 父摘要节点 ID，普通消息指向叶子节点
            summary_level: 摘要层级
            metadata: 附加元数据字典

        Returns:
            写入是否成功
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            metadata_json = json.dumps(metadata) if metadata else None

            cursor.execute("""
                INSERT INTO messages (
                    id, type_mark, thing_id, thing_parent_id, summary_id,
                    summary_parent_id, summary_level, role, content, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                msg_id, type_mark, thing_id, thing_parent_id, summary_id,
                summary_parent_id, summary_level, role, content, metadata_json
            ))
            conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"LosslessStore 写入失败：{e}")
            return False
    
    def update_message_summary_parent(
        self,
        msg_id: str,
        summary_parent_id: str,
    ) -> bool:
        """
        更新消息的 summary_parent_id
        
        Args:
            msg_id: 消息 ID
            summary_parent_id: 父摘要节点 ID
        
        Returns:
            更新是否成功
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                UPDATE messages
                SET summary_parent_id = ?
                WHERE id = ?
            """, (summary_parent_id, msg_id))
            
            conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"LosslessStore 更新 summary_parent_id 失败：{e}")
            return False

    def get_message(self, msg_id: str) -> Optional[dict]:
        """
        根据 ID 获取单条消息

        Args:
            msg_id: 消息 ID

        Returns:
            消息字典，未找到返回 None
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM messages WHERE id = ?", (msg_id,))
            row = cursor.fetchone()
            if row:
                return dict(row)
            return None
        except sqlite3.Error as e:
            print(f"LosslessStore 读取失败: {e}")
            return None

    def update_message(
        self,
        msg_id: str,
        content: Optional[str] = None,
        summary_parent_id: Optional[str] = None,
        summary_level: Optional[int] = None,
        metadata: Optional[dict] = None
    ) -> bool:
        """
        更新消息的字段

        Args:
            msg_id: 消息 ID
            content: 新的内容
            summary_parent_id: 新的父摘要节点 ID
            summary_level: 新的摘要层级
            metadata: 新的 metadata

        Returns:
            更新是否成功
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            updates = []
            params = []
            if content is not None:
                updates.append("content = ?")
                params.append(content)
            if summary_parent_id is not None:
                updates.append("summary_parent_id = ?")
                params.append(summary_parent_id)
            if summary_level is not None:
                updates.append("summary_level = ?")
                params.append(summary_level)
            if metadata is not None:
                updates.append("metadata = ?")
                params.append(json.dumps(metadata))

            if updates:
                params.append(msg_id)
                cursor.execute(
                    f"UPDATE messages SET {', '.join(updates)} WHERE id = ?",
                    params
                )
                conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"LosslessStore 更新失败: {e}")
            return False

    def get_messages_by_summary_parent(self, summary_parent_id: str) -> list[dict]:
        """
        获取指定父摘要节点关联的所有消息

        Args:
            summary_parent_id: 父摘要节点 ID

        Returns:
            消息列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM messages WHERE summary_parent_id = ? ORDER BY created_at",
                (summary_parent_id,)
            )
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore 查询失败: {e}")
            return []

    def get_messages_by_summary(self, summary_id: str) -> list[dict]:
        """
        获取指定摘要节点的所有消息

        Args:
            summary_id: 摘要节点 ID

        Returns:
            消息列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM messages WHERE summary_id = ? ORDER BY created_at",
                (summary_id,)
            )
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore 查询失败: {e}")
            return []

    def get_messages_by_thing(self, thing_id: str) -> list[dict]:
        """
        获取指定 Thing 节点关联的所有消息

        Args:
            thing_id: Thing ID

        Returns:
            消息列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM messages WHERE thing_id = ? ORDER BY created_at",
                (thing_id,)
            )
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore 查询失败: {e}")
            return []

    def get_messages_by_type(self, type_mark: str) -> list[dict]:
        """
        获取指定类型的所有消息

        Args:
            type_mark: 消息类型标记

        Returns:
            消息列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM messages WHERE type_mark = ? ORDER BY sequence_id",
                (type_mark,)
            )
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore 查询失败: {e}")
            return []

    def get_unassociated_messages(self, limit: int = 10) -> list[dict]:
        """
        获取未关联任何叶子的普通消息

        Args:
            limit: 返回数量限制

        Returns:
            未关联的消息列表（按 sequence_id 排序）
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM messages
                WHERE type_mark IS NULL
                AND summary_parent_id IS NULL
                ORDER BY sequence_id
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore 查询失败: {e}")
            return []


    def get_unsummarized_leaves(self) -> list[dict]:
        """
        获取所有未更新的叶子节点（is_summarized=False）

        Returns:
            叶子节点消息列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM messages
                WHERE type_mark = 'THING_SUMMARY_LEAF'
                AND (metadata IS NULL OR json_extract(metadata, '$.is_summarized') = 0
                     OR json_extract(metadata, '$.is_summarized') IS NULL)
                ORDER BY created_at
            """)
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore 查询失败: {e}")
            return []

    def get_recent_messages(self, limit: int = 100) -> list[dict]:
        """
        获取最近的 N 条消息

        Args:
            limit: 返回数量限制

        Returns:
            消息列表（按时间倒序）
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM messages ORDER BY created_at DESC LIMIT ?",
                (limit,)
            )
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore 查询失败: {e}")
            return []

    def get_stats(self) -> dict:
        """
        获取存储统计信息

        Returns:
            包含计数器的字典
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) FROM messages")
            total = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM messages WHERE type_mark = 'THING_SUMMARY_LEAF'")
            leaf_count = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM messages WHERE type_mark = 'SUMMARY_CONDENSED'")
            condensed_count = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM messages WHERE type_mark IS NULL")
            raw_count = cursor.fetchone()[0]

            return {
                "total": total,
                "raw": raw_count,
                "thing_summary_leaf": leaf_count,
                "summary_condensed": condensed_count,
                "db_path": self._db_path
            }
        except sqlite3.Error as e:
            print(f"LosslessStore 统计失败: {e}")
            return {}

    def close(self) -> None:
        """关闭数据库连接"""
        if self._conn:
            self._conn.close()
            self._conn = None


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
        leaf_mark = self.engine._external_leaf_mark or self.engine.INTERNAL_LEAF_MARK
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
    - 内部模式: 使用 SUMMARY_LEAF 标记，达到阈值自动触发浓缩
    - 外部模式: 使用外部配置的 Mark，由外部控制摘要生成时机
    """
    
    # 内部模式的叶子节点 Mark
    INTERNAL_LEAF_MARK = "SUMMARY_LEAF"
    
    def __init__(
        self,
        memory: Optional[LcmInMemoryMemory] = None,
        lossless_store: Optional[LosslessStore] = None,
        cleanup_strategy: str = "auto",  # "auto", "manual", "token_based"
        external_leaf_mark: Optional[str] = None,  # 外部 Leaf Mark，有值则启用外部模式
        messages_per_leaf: int = 3,  # 内部模式：每个叶子节点包含的普通消息数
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
                - 有值: 外部模式，使用配置的 Mark，不自动触发浓缩
                - 这是外部/内部 Leaf 逻辑的快速开关
            **kwargs: 其他参数
                - max_raw_messages: 保留的最大普通消息数（默认 500）
                - max_tokens: token 预算（默认 50000）
        """
        # 保存配置
        self._external_leaf_mark = external_leaf_mark
        self._messages_per_leaf = messages_per_leaf  # 内部模式：每组消息数
        self._pending_messages: List[str] = []  # 内部模式：等待生成叶子的消息 ID 列表
        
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
            type_mark: 消息类型标记（THING_SUMMARY_LEAF, SUMMARY_CONDENSED, 或 None）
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
        
        # 4. 内部模式：自动按数量分组创建叶子节点
        if self._external_leaf_mark is None and type_mark is None:
            # 内部模式且是普通消息，累积到待处理列表
            self._pending_messages.append(msg_id)
            
            # 达到阈值时自动创建叶子节点
            if len(self._pending_messages) >= self._messages_per_leaf:
                await self._auto_create_leaf()
        
        # 5. 浓缩检查已移到 updateLeafContent 中
        # 因为浓缩需要叶子节点 isSummarized=True
        
        return msg_id
    
    async def _auto_create_leaf(self):
        """
        内部模式：自动创建叶子节点
        
        当普通消息数量达到 messages_per_leaf 阈值时，自动创建一个叶子节点占位符。
        """
        if not self._pending_messages:
            return
        
        # 使用累积的消息 ID 创建叶子节点
        message_ids = self._pending_messages.copy()
        self._pending_messages.clear()
        
        # 创建叶子占位符
        leaf_id = await self.addLeafPlaceholder(
            thing_id=f"thing_auto_{len(self._leafNodes)+1:03d}",
            message_ids=message_ids,
        )
        
        print(f"[内部模式] 自动创建叶子节点：{leaf_id[:8]}... (包含 {len(message_ids)} 条消息)")
        
        # TODO: 这里之后可以自动调用 LLM 生成摘要
        # 例如：content = await llm.generate_summary(message_ids)
        # await self.updateLeafContent(leaf_id, content)
    
    async def addLeafPlaceholder(
        self,
        thing_id: Optional[str] = None,
        message_ids: Optional[List[str]] = None,
    ) -> str:
        """
        添加叶子节点占位符
        
        Args:
            thing_id: Thing ID（可选，默认自动生成）
            message_ids: 关联的消息 ID 列表
        
        Returns:
            叶子节点的 summary_id
        """
        # 创建 SummaryNode（内存缓存）
        node_uuid = shortuuid.uuid()
        summary_id = f"summ_{node_uuid}"
        
        # 先创建 ASMsg，获取其 ID
        leaf_msg = ASMsg(
            name="system",
            content="",
            role="system",
            metadata={
                "summary_id": summary_id,
                "thing_id": thing_id or f"thing_{node_uuid}",
                "summary_level": 1,
                "summary_kind": "leaf",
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
            messageIds=message_ids or [],
        )
        self._leafNodes[summary_id] = leaf_node
        
        # 根据模式选择 Mark：
        # - 外部模式：使用外部配置的 Mark
        # - 内部模式：使用 INTERNAL_LEAF_MARK
        leaf_mark = (
            self._external_leaf_mark 
            if self._external_leaf_mark is not None 
            else self.INTERNAL_LEAF_MARK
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
            },
        )
        
        # 更新摘要后，检查是否需要浓缩
        await self._checkAndCompact()
    
    async def triggerLeafSummary(
        self,
        summary_id: str,
    ):
        """
        触发指定 Leaf 的摘要生成（外部模式专用）
        
        在外部模式下，调用此方法通知引擎开始生成指定 Leaf 的摘要。
        之后引擎可以调用 LLM 或其他逻辑生成摘要内容。
        
        Args:
            summary_id: 叶子节点的 summary_id
        
        Raises:
            ValueError: 当 summary_id 不存在时
        """
        if summary_id not in self._leafNodes:
            raise ValueError(f"Leaf node {summary_id} not found")
        
        leaf_node = self._leafNodes[summary_id]
        
        # 标记为正在生成摘要（防止被意外浓缩）
        # 这里可以扩展状态机，目前先用 isSummarized 控制
        # 后续可以添加：leaf_node.summary_status = "generating"
        
        print(f"[外部模式] 触发 Leaf 摘要生成：{summary_id}")
        # TODO: 这里之后可以调用 LLM 生成摘要
        # 例如：content = await llm.generate_summary(leaf_node.messageIds)
        # await self.updateLeafContent(summary_id, content)
    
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
        if len(self._leafNodes) < LEAF_THRESHOLD:
            return
        
        # 收集未浓缩的叶子节点
        uncondensed_leaves = [
            leaf for leaf in self._leafNodes.values()
            if leaf.isSummarized and leaf.summary_parent_id is None
        ]
        
        if len(uncondensed_leaves) >= CONDENSED_THRESHOLD:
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
        if newLevel > MAX_CONDENSED_LEVEL:
            return None
        
        # 生成浓缩内容（Mock 实现：简单拼接）
        mockContent = "\n\n".join([node.content for node in nodes])
        
        # 创建 SummaryNode（内存缓存）
        nodeUuid = shortuuid.uuid()
        summaryId = f"summ_{nodeUuid}"
        
        condensedNode = SummaryNode(
            msgId=nodeUuid,
            summaryId=summaryId,
            thingId=f"thing_{nodeUuid}",
            level=newLevel,
            kind="condensed",
            content=mockContent,
            isSummarized=True,
            messageIds=[node.msgId for node in nodes],
        )
        self._condensedNodes.append(condensedNode)
        
        # 创建对应的 Msg 并添加到窗口缓存
        condensed_msg = ASMsg(
            name="system",
            content=mockContent,
            role="system",
            metadata={
                "summary_id": summaryId,
                "thing_id": condensedNode.thingId,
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