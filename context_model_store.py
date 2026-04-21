#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Context Model Store - LCM 数据模型和存储层

包含:
1. Mark 定义 (MemoryMark)
2. 数据类 (SummaryNode, TokenEstimator, ContextBudget, ActiveContext)
3. 持久化存储 (LosslessStore)
"""

import json
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List
from agentscope.message import Msg as ASMsg


# 默认数据库路径常量
# 支持从环境变量读取，或基于当前工作目录
import os
_db_path = os.environ.get('LCM_DB_PATH')
if _db_path:
    DEFAULT_DB_PATH = _db_path
else:
    # 默认使用相对路径
    DEFAULT_DB_PATH = "./lcm_workspace/lossless_store.db"


# ============================================================================
# Mark 定义（外部实现）
# ============================================================================

class MemoryMark:
    """LCM 消息类型标记（定义在 InMemoryMemory 外部）"""
    
    # 叶子节点（内部模式）
    SUMMARY_LEAF = "SUMMARY_LEAF"
    
    # 浓缩节点（上层）
    SUMMARY_CONDENSED = "SUMMARY_CONDENSED"



# ============================================================================
# 数据类定义
# ============================================================================

@dataclass
class SummaryNode:
    """摘要节点 - 对应 LCM 论文中的 Summary Node"""
    msgId: str
    summaryId: str
    thingId: Optional[str]  # 内部模式下可以为 None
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
# store dao 类定义
# ============================================================================

class LosslessStore:
    """
    SQLite 持久化存储 - 支持 LCM 无损上下文管理的消息存储

    数据表设计:
    - sequence_id: (PRIMARY KEY) INTEGER PRIMARY KEY AUTOINCREMENT
    - id: 消息唯一标识，使用 Msg.id 或 shortuuid.uuid()
    - type_mark: 消息类型标记
      * 内部模式：SUMMARY_LEAF / SUMMARY_CONDENSED / NULL
      * 外部模式：外部配置的 Mark / SUMMARY_CONDENSED / NULL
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
            type_mark: 消息类型标记
              * 内部模式：SUMMARY_LEAF / SUMMARY_CONDENSED / None
              * 外部模式：外部配置的 Mark / SUMMARY_CONDENSED / None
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
    
    def count_unsummarized_messages(self) -> int:
        """
        统计未被 leaf 覆盖的普通消息数量
        
        查询条件：
        - type_mark IS NULL（普通消息）
        - summary_parent_id IS NULL（没有被 leaf 覆盖）
        
        Returns:
            消息数量
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT COUNT(*) 
                FROM messages
                WHERE type_mark IS NULL
                AND summary_parent_id IS NULL
            """)
            
            count = cursor.fetchone()[0]
            return count
        except sqlite3.Error as e:
            print(f"LosslessStore 统计未摘要消息失败：{e}")
            return 0
    
    def get_unsummarized_messages(self, limit: int = 8) -> List[dict]:
        """
        获取未被 leaf 覆盖的普通消息（限制数量）
        
        查询条件：
        - type_mark IS NULL（普通消息）
        - summary_parent_id IS NULL（没有被 leaf 覆盖）
        
        Args:
            limit: 最大返回数量，默认 8 条
        
        Returns:
            消息列表，包含 id, sequence_id 等字段（已按 sequence_id 排序）
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, sequence_id, role, content, created_at
                FROM messages
                WHERE type_mark IS NULL
                AND summary_parent_id IS NULL
                ORDER BY sequence_id ASC
                LIMIT ?
            """, (limit,))
            
            rows = cursor.fetchall()
            
            # 转换为字典列表
            messages = []
            for row in rows:
                messages.append({
                    'id': row[0],
                    'sequence_id': row[1],
                    'role': row[2],
                    'content': row[3],
                    'created_at': row[4],
                })
            
            return messages
        except sqlite3.Error as e:
            print(f"LosslessStore 查询未摘要消息失败：{e}")
            return []
    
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
    
    def validate_message_ids_exist(self, message_ids: List[str]) -> tuple[bool, List[str]]:
        """
        验证消息 ID 列表是否都存在于数据库中
        
        Args:
            message_ids: 消息 ID 列表
        
        Returns:
            (all_exist, missing_ids) 元组：
            - all_exist: 是否所有 ID 都存在
            - missing_ids: 不存在的 ID 列表（如果 all_exist 为 True 则为空列表）
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            if not message_ids:
                return (False, [])
            
            # 使用 COUNT 快速验证
            placeholders = ','.join('?' * len(message_ids))
            cursor.execute(f"""
                SELECT COUNT(*) as cnt
                FROM messages
                WHERE id IN ({placeholders})
            """, message_ids)
            
            count = cursor.fetchone()[0]
            
            # 如果数量不匹配，查询具体哪些 ID 不存在
            if count != len(message_ids):
                # 查询存在的 ID
                cursor.execute(f"""
                    SELECT id
                    FROM messages
                    WHERE id IN ({placeholders})
                """, message_ids)
                
                existing_ids = {row[0] for row in cursor.fetchall()}
                missing_ids = [mid for mid in message_ids if mid not in existing_ids]
                
                return (False, missing_ids)
            
            return (True, [])
            
        except sqlite3.Error as e:
            print(f"LosslessStore 验证消息 ID 失败：{e}")
            return (False, message_ids)  # 出错时假设所有 ID 都不存在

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


    def get_all_messages(self) -> list[dict]:
        """
        获取所有消息（用于加载到内存缓存）
        
        Returns:
            所有消息列表（按 sequence_id 排序）
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, sequence_id, type_mark, thing_id, summary_id,
                       summary_parent_id, summary_level, role, content,
                       created_at, metadata
                FROM messages
                ORDER BY sequence_id
            """)
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore 查询失败：{e}")
            return []
    
    def get_messages_since(self, since_id: str, limit: Optional[int] = None) -> List[dict]:
        """
        获取指定消息之后的所有消息（用于压缩）
        
        Args:
            since_id: 起始消息 ID（包含）
            limit: 最大返回数量，None 表示不限制
        
        Returns:
            消息列表（按 sequence_id 排序，从远到新）
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 先查询 since_id 对应的 sequence_id
            cursor.execute("SELECT sequence_id FROM messages WHERE id = ?", (since_id,))
            row = cursor.fetchone()
            if not row:
                return []
            
            since_sequence_id = row['sequence_id']
            
            # 查询该 sequence_id 之后的所有消息
            if limit:
                cursor.execute("""
                    SELECT id, sequence_id, type_mark, thing_id, summary_id,
                           summary_parent_id, summary_level, role, content,
                           created_at, metadata
                    FROM messages
                    WHERE sequence_id >= ?
                    ORDER BY sequence_id
                    LIMIT ?
                """, (since_sequence_id, limit))
            else:
                cursor.execute("""
                    SELECT id, sequence_id, type_mark, thing_id, summary_id,
                           summary_parent_id, summary_level, role, content,
                           created_at, metadata
                    FROM messages
                    WHERE sequence_id >= ?
                    ORDER BY sequence_id
                """, (since_sequence_id,))
            
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"LosslessStore get_messages_since 查询失败：{e}")
            return []

    def get_unsummarized_leaves(self, leaf_mark: str) -> list[dict]:
        """
        获取所有未更新的叶子节点（is_summarized=False）

        Args:
            leaf_mark: 叶子节点的 Mark（内部模式：SUMMARY_LEAF，外部模式：外部配置的 Mark）

        Returns:
            叶子节点消息列表
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT * FROM messages
                WHERE type_mark = ?
                AND (metadata IS NULL OR json_extract(metadata, '$.is_summarized') = 0
                     OR json_extract(metadata, '$.is_summarized') IS NULL)
                ORDER BY created_at
            """, (leaf_mark,))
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

    def get_stats(self, leaf_mark: str = "SUMMARY_LEAF") -> dict:
        """
        获取存储统计信息

        Args:
            leaf_mark: 叶子节点的 Mark（默认 SUMMARY_LEAF）

        Returns:
            包含计数器的字典
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) FROM messages")
            total = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM messages WHERE type_mark = ?", (leaf_mark,))
            leaf_count = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM messages WHERE type_mark = 'SUMMARY_CONDENSED'")
            condensed_count = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM messages WHERE type_mark IS NULL")
            raw_count = cursor.fetchone()[0]

            return {
                "total": total,
                "raw": raw_count,
                "leaf": leaf_count,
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
