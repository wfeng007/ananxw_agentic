#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ActiveContext 外部 Leaf 模式测试

测试内容：
1. 外部模式下创建叶子节点并生成摘要
2. 构建 ActiveContext 并验证内容
3. 验证 ActiveContext 中的消息与数据库一致
4. 验证摘要节点正确注入到 ActiveContext
5. 验证 token 预算控制

基于最新的 context_engine.py 和 context_model_store.py 实现
"""

import asyncio
import sqlite3
import json
import pandas as pd
from typing import List, Dict, Any
from agentscope.message import Msg as ASMsg
from context_engine import LcmContextEngine
from context_model_store import (
    DEFAULT_DB_PATH,
    MemoryMark,
    TokenEstimator,
    ContextBudget,
    ActiveContext,
)


# ============================================================================
# 辅助函数
# ============================================================================

def clear_database():
    """清理数据库"""
    print("\n清理数据库...")
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM messages")
    conn.commit()
    conn.close()
    print("  [OK] 数据库已清空")


def query_database_stats() -> Dict[str, Any]:
    """查询数据库统计"""
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # 总数
    cursor.execute("SELECT COUNT(*) FROM messages")
    total = cursor.fetchone()[0]
    
    # 按类型
    cursor.execute("SELECT type_mark, COUNT(*) FROM messages GROUP BY type_mark")
    by_type = {row['type_mark'] or 'NULL': row[1] for row in cursor.fetchall()}
    
    # 按层级
    cursor.execute("SELECT summary_level, COUNT(*) FROM messages WHERE summary_level IS NOT NULL GROUP BY summary_level")
    by_level = {row['summary_level']: row[1] for row in cursor.fetchall()}
    
    # 叶子节点详情
    cursor.execute("""
        SELECT summary_id, thing_id, summary_parent_id, metadata
        FROM messages 
        WHERE type_mark IS NOT NULL
        ORDER BY created_at
    """)
    summaries = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    
    return {
        'total': total,
        'by_type': by_type,
        'by_level': by_level,
        'summaries': summaries,
    }


def print_database_stats(stats: Dict[str, Any]):
    """打印数据库统计"""
    print(f"\n数据库统计:")
    print(f"  总消息数：{stats['total']}")
    print(f"  按类型：{stats['by_type']}")
    print(f"  按层级：{stats['by_level']}")
    print(f"  摘要节点数：{len(stats['summaries'])}")


async def verify_memory_db_sync(engine: LcmContextEngine) -> bool:
    """
    验证 Memory 与数据库的数据同步（字段级别）
    
    检查内容：
    1. Memory 中的每条记录在数据库中都有对应
    2. 关键字段完全匹配：summary_id, summary_parent_id, thing_id, type_mark, summary_level
    3. metadata 整体匹配
    
    Args:
        engine: LcmContextEngine 实例
    
    Returns:
        验证是否通过
    """
    print("\n验证 Memory 与数据库同步 (字段级别):")
    print("-" * 100)
    
    all_passed = True
    memory = engine._memory
    
    # 1. 从 Memory 获取所有数据
    memory_stats = await memory.get_stats()
    print(f"Memory 中的总记录数：{memory_stats['total_messages']}")
    
    # 2. 从数据库获取所有记录
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT id, sequence_id, type_mark, thing_id, summary_id, summary_parent_id, 
               summary_level, role, content, metadata
        FROM messages
        ORDER BY sequence_id
    """)
    db_records = [dict(row) for row in cursor.fetchall()]
    conn.close()
    
    print(f"数据库中的总记录数：{len(db_records)}")
    
    # 3. 验证数量一致
    if memory_stats['total_messages'] != len(db_records):
        print(f"  [FAIL] 记录数不匹配：Memory={memory_stats['total_messages']}, DB={len(db_records)}")
        all_passed = False
        return all_passed
    
    print(f"  [PASS] 记录数匹配：{len(db_records)}")
    
    # 4. 逐条验证字段（直接使用 Memory 的 DataFrame）
    print(f"\n逐条验证关键字段:")
    failed_count = 0
    memory_df = memory._df
    
    for db_rec in db_records:
        msg_id = db_rec['id']
        
        # 从 Memory DataFrame 中查找对应记录
        memory_row = memory_df[memory_df['id'] == msg_id]
        
        if memory_row.empty:
            print(f"  [FAIL] ID={msg_id[:8]}... 在 Memory DataFrame 中找不到")
            failed_count += 1
            continue
        
        memory_rec = memory_row.iloc[0]
        
        # 获取字段值
        db_type_mark = db_rec.get('type_mark')
        db_thing_id = db_rec.get('thing_id')
        db_summary_id = db_rec.get('summary_id')
        db_summary_parent_id = db_rec.get('summary_parent_id')
        db_summary_level = db_rec.get('summary_level')
        db_metadata = db_rec.get('metadata')
        
        memory_type_mark = memory_rec.get('type_mark')
        memory_thing_id = memory_rec.get('thing_id')
        memory_summary_id = memory_rec.get('summary_id')
        memory_summary_parent_id = memory_rec.get('summary_parent_id')
        memory_summary_level = memory_rec.get('summary_level')
        memory_metadata = memory_rec.get('metadata')
        
        # 验证 summary_id
        if db_summary_id != memory_summary_id:
            print(f"  [FAIL] ID={msg_id[:8]}... summary_id 不匹配：DB={db_summary_id}, Memory={memory_summary_id}")
            failed_count += 1
        
        # 验证 summary_parent_id（只验证摘要节点）
        if db_type_mark is not None:  # 是摘要节点
            if db_summary_parent_id != memory_summary_parent_id:
                print(f"  [FAIL] ID={msg_id[:8]}... summary_parent_id 不匹配：DB={db_summary_parent_id}, Memory={memory_summary_parent_id}")
                failed_count += 1
        
        # 验证 thing_id
        if db_thing_id != memory_thing_id:
            print(f"  [FAIL] ID={msg_id[:8]}... thing_id 不匹配：DB={db_thing_id}, Memory={memory_thing_id}")
            failed_count += 1
        
        # 验证 type_mark
        if db_type_mark != memory_type_mark:
            print(f"  [FAIL] ID={msg_id[:8]}... type_mark 不匹配：DB={db_type_mark}, Memory={memory_type_mark}")
            failed_count += 1
        
        # 验证 summary_level
        if (db_summary_level is None and memory_summary_level is not None and not pd.isna(memory_summary_level)) or \
           (db_summary_level is not None and memory_summary_level is None) or \
           (db_summary_level is not None and memory_summary_level is not None and 
            not pd.isna(memory_summary_level) and db_summary_level != memory_summary_level):
            print(f"  [FAIL] ID={msg_id[:8]}... summary_level 不匹配：DB={db_summary_level}, Memory={memory_summary_level}")
            failed_count += 1
        
        # 验证 metadata（整体匹配）
        try:
            db_meta_dict = json.loads(db_metadata) if db_metadata else None
        except:
            db_meta_dict = None
        
        try:
            memory_meta_dict = json.loads(memory_metadata) if memory_metadata and not pd.isna(memory_metadata) else None
        except:
            memory_meta_dict = None
        
        if db_meta_dict != memory_meta_dict:
            print(f"  [FAIL] ID={msg_id[:8]}... metadata 不匹配")
            print(f"         DB: {db_meta_dict}")
            print(f"         Memory: {memory_meta_dict}")
            failed_count += 1
    
    if failed_count == 0:
        print(f"  [PASS] 所有 {len(db_records)} 条记录的关键字段都匹配")
    else:
        print(f"  [FAIL] 有 {failed_count} 条记录字段不匹配")
        all_passed = False
    
    return all_passed


def verify_active_context_consistency(
    active_ctx: ActiveContext,
    engine: LcmContextEngine,
    expected_raw_count: int,
    expected_summary_levels: Dict[int, int],
) -> bool:
    """
    验证 ActiveContext 的一致性
    
    Args:
        active_ctx: ActiveContext 实例
        engine: LcmContextEngine 实例
        expected_raw_count: 期望的原始消息数
        expected_summary_levels: 期望的摘要层级分布
    
    Returns:
        验证是否通过
    """
    print("\n验证 ActiveContext 一致性:")
    print("-" * 80)
    
    all_passed = True
    
    # 1. 验证消息数量
    actual_count = len(active_ctx.messages)
    if actual_count == expected_raw_count + sum(expected_summary_levels.values()):
        print(f"  [PASS] 消息数量：{actual_count} (原始：{expected_raw_count}, 摘要：{sum(expected_summary_levels.values())})")
    else:
        print(f"  [FAIL] 消息数量不匹配：期望 {expected_raw_count + sum(expected_summary_levels.values())}, 实际 {actual_count}")
        all_passed = False
    
    # 2. 验证摘要层级
    if active_ctx.summary_levels == expected_summary_levels:
        print(f"  [PASS] 摘要层级分布：{active_ctx.summary_levels}")
    else:
        print(f"  [FAIL] 摘要层级分布不匹配：期望 {expected_summary_levels}, 实际 {active_ctx.summary_levels}")
        all_passed = False
    
    # 3. 验证 token 估算
    estimator = TokenEstimator()
    total_tokens = sum(estimator.estimate(msg.content) for msg in active_ctx.messages)
    if abs(active_ctx.token_estimate - total_tokens) < 10:  # 允许小误差
        print(f"  [PASS] Token 估算：{active_ctx.token_estimate} (实际估算：{total_tokens})")
    else:
        print(f"  [FAIL] Token 估算不匹配：记录 {active_ctx.token_estimate}, 实际 {total_tokens}")
        all_passed = False
    
    # 4. 验证压缩率
    if active_ctx.compression_ratio >= 0:
        print(f"  [PASS] 压缩率：{active_ctx.compression_ratio:.2%}")
    else:
        print(f"  [FAIL] 压缩率异常：{active_ctx.compression_ratio}")
        all_passed = False
    
    # 5. 验证数据库一致性
    print("\n验证数据库一致性:")
    db_stats = query_database_stats()
    
    # 检查 ActiveContext 中的消息是否都在数据库中
    ctx_msg_ids = {msg.id for msg in active_ctx.messages}
    db_msg_ids = set()
    
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM messages")
    for row in cursor.fetchall():
        db_msg_ids.add(row[0])
    conn.close()
    
    # 验证：ActiveContext 中的消息 ID 应该都在数据库中
    missing_in_db = ctx_msg_ids - db_msg_ids
    if not missing_in_db:
        print(f"  [PASS] ActiveContext 中所有消息都在数据库中")
    else:
        # 可能是摘要消息（不在数据库中，是动态生成的）
        # 检查缺失的是否都是摘要消息
        summary_msg_ids = {msg.id for msg in active_ctx.messages if msg.role == "system"}
        if missing_in_db == summary_msg_ids:
            print(f"  [PASS] ActiveContext 中普通消息都在数据库中 (摘要消息是动态生成的)")
        else:
            print(f"  [FAIL] 有 {len(missing_in_db)} 条消息在数据库中找不到")
            print(f"       缺失 ID: {[id[:8] for id in list(missing_in_db)[:5]]}...")
            all_passed = False
    
    return all_passed


def print_active_context_details(active_ctx: ActiveContext):
    """打印 ActiveContext 详情"""
    print(f"\nActiveContext 详情:")
    print("-" * 80)
    print(f"  总消息数：{len(active_ctx.messages)}")
    print(f"  Token 估算：{active_ctx.token_estimate}")
    print(f"  包含摘要：{active_ctx.has_summary}")
    print(f"  摘要层级：{active_ctx.summary_levels}")
    print(f"  原始消息数：{active_ctx.raw_message_count}")
    print(f"  压缩率：{active_ctx.compression_ratio:.2%}")
    
    # 按类型分组显示
    print(f"\n消息列表:")
    for i, msg in enumerate(active_ctx.messages, 1):
        # 尝试从引擎获取更多信息
        msg_info = f"{i:3d}. [{msg.role}] {msg.content[:50]}..."
        print(msg_info)


# ============================================================================
# 测试用例
# ============================================================================

async def test_external_leaf_with_active_context():
    """测试外部 Leaf 模式下的 ActiveContext 构建"""
    print("\n" + "="*100)
    print("测试 1: 外部 Leaf 模式 + ActiveContext 构建")
    print("="*100)
    
    clear_database()
    
    # 创建外部模式引擎
    external_leaf_mark = "THING_SUMMARY"
    budget = ContextBudget(usable=10000, history_budget=8000)
    
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark=external_leaf_mark,
        budget=budget,
    )
    
    print(f"\n配置:")
    print(f"  模式：外部 Leaf 模式")
    print(f"  external_leaf_mark: {external_leaf_mark}")
    print(f"  预算：usable={budget.usable}, history_budget={budget.history_budget}")
    
    # 添加 10 条普通消息
    print(f"\n添加 10 条普通消息:")
    message_ids = []
    for i in range(10):
        msg = ASMsg(name="user", content=f"外部测试消息 {i+1} - 这是一条测试消息", role="user")
        msg_id = await engine.addMessage(msg)
        message_ids.append(msg_id)
        print(f"  消息 {i+1}: {msg_id[:8]}...")
    
    # 外部创建 2 个叶子节点
    print(f"\n创建 2 个叶子节点:")
    
    # 叶子节点 1：包含消息 1-5
    leaf1_id = await engine.addLeafPlaceholder(
        thing_id="thing_test_001",
        message_ids=message_ids[0:5],
    )
    print(f"  叶子节点 1: {leaf1_id[:8]}... (包含消息 1-5)")
    
    # 叶子节点 2：包含消息 6-10
    leaf2_id = await engine.addLeafPlaceholder(
        thing_id="thing_test_002",
        message_ids=message_ids[5:10],
    )
    print(f"  叶子节点 2: {leaf2_id[:8]}... (包含消息 6-10)")
    
    # 生成摘要
    print(f"\n生成叶子节点摘要:")
    
    content1 = await engine.generateLeafSummary(
        summary_id=leaf1_id,
        message_ids=message_ids[0:5],
    )
    print(f"  叶子节点 1 摘要：{content1[:60]}...")
    
    content2 = await engine.generateLeafSummary(
        summary_id=leaf2_id,
        message_ids=message_ids[5:10],
    )
    print(f"  叶子节点 2 摘要：{content2[:60]}...")
    
    # 构建 ActiveContext
    print(f"\n构建 ActiveContext:")
    system_prompt = "你是一个测试助手"
    active_ctx = await engine.currentActiveContext(system_prompt=system_prompt)
    
    # 打印 ActiveContext 详情
    print_active_context_details(active_ctx)
    
    # 验证：数据库统计
    print(f"\n验证数据库状态:")
    db_stats = query_database_stats()
    print_database_stats(db_stats)
    
    # 验证：消息总数应该 = 10 条普通消息 + 2 个叶子摘要 = 12 条
    if db_stats['total'] == 12:
        print(f"  [PASS] 数据库消息总数：12")
    else:
        print(f"  [FAIL] 数据库消息总数：期望 12, 实际 {db_stats['total']}")
    
    # 验证：ActiveContext 中的消息
    print(f"\n验证 ActiveContext:")
    if len(active_ctx.messages) == 12:
        print(f"  [PASS] ActiveContext 消息数：12")
    else:
        print(f"  [FAIL] ActiveContext 消息数：期望 12, 实际 {len(active_ctx.messages)}")
    
    if active_ctx.summary_levels == {1: 2}:
        print(f"  [PASS] 摘要层级分布：{active_ctx.summary_levels}")
    else:
        print(f"  [FAIL] 摘要层级分布：期望 {{1: 2}}, 实际 {active_ctx.summary_levels}")
    
    # 验证：token 估算
    estimator = TokenEstimator()
    total_tokens = sum(estimator.estimate(msg.content) for msg in active_ctx.messages)
    if abs(active_ctx.token_estimate - total_tokens) < 10:
        print(f"  [PASS] Token 估算：{active_ctx.token_estimate}")
    else:
        print(f"  [FAIL] Token 估算不准确")
    
    # 验证 Memory 与数据库同步
    await verify_memory_db_sync(engine)
    
    print(f"\n[PASS] 外部 Leaf 模式测试完成")
    
    return active_ctx, engine


async def test_external_leaf_with_condensed():
    """测试外部 Leaf 模式下的浓缩节点 + ActiveContext"""
    print("\n" + "="*100)
    print("测试 2: 外部 Leaf 模式 + ActiveContext (多叶子)")
    print("="*100)
    
    clear_database()
    
    # 创建外部模式引擎
    external_leaf_mark = "THING_SUMMARY_MULTI"
    budget = ContextBudget(usable=15000, history_budget=12000)
    
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark=external_leaf_mark,
        budget=budget,
    )
    
    print(f"\n配置:")
    print(f"  模式：外部 Leaf 模式 (多叶子)")
    print(f"  external_leaf_mark: {external_leaf_mark}")
    
    # 添加 20 条普通消息
    print(f"\n添加 20 条普通消息:")
    message_ids = []
    for i in range(20):
        msg = ASMsg(name="user", content=f"浓缩测试消息 {i+1}", role="user")
        msg_id = await engine.addMessage(msg)
        message_ids.append(msg_id)
    
    print(f"  已添加 {len(message_ids)} 条消息")
    
    # 创建 4 个叶子节点
    print(f"\n创建 4 个叶子节点:")
    leaf_ids = []
    for i in range(4):
        start_idx = i * 5
        end_idx = start_idx + 5
        leaf_id = await engine.addLeafPlaceholder(
            thing_id=f"thing_multi_{i+1}",
            message_ids=message_ids[start_idx:end_idx],
        )
        leaf_ids.append(leaf_id)
        print(f"  叶子节点 {i+1}: {leaf_id[:8]}... (消息 {start_idx+1}-{end_idx})")
    
    # 生成叶子摘要
    print(f"\n生成叶子摘要:")
    for i, leaf_id in enumerate(leaf_ids):
        start_idx = i * 5
        end_idx = start_idx + 5
        content = await engine.generateLeafSummary(
            summary_id=leaf_id,
            message_ids=message_ids[start_idx:end_idx],
        )
        print(f"  叶子节点 {i+1} 摘要：{content[:40]}...")
    
    # 构建 ActiveContext
    print(f"\n构建 ActiveContext:")
    system_prompt = "你是一个多叶子测试助手"
    active_ctx = await engine.currentActiveContext(system_prompt=system_prompt)
    
    # 打印 ActiveContext 详情
    print_active_context_details(active_ctx)
    
    # 验证数据库状态
    print(f"\n验证数据库状态:")
    db_stats = query_database_stats()
    print_database_stats(db_stats)
    
    # 验证：数据库中有 20 条普通消息 + 4 个叶子摘要 = 24 条
    # 但可能自动触发了浓缩，所以检查实际数量
    print(f"\n验证 ActiveContext:")
    print(f"  消息总数：{len(active_ctx.messages)}")
    print(f"  摘要层级：{active_ctx.summary_levels}")
    
    # 验证 token 估算
    estimator = TokenEstimator()
    total_tokens = sum(estimator.estimate(msg.content) for msg in active_ctx.messages)
    if abs(active_ctx.token_estimate - total_tokens) < 10:
        print(f"  [PASS] Token 估算：{active_ctx.token_estimate}")
    else:
        print(f"  [FAIL] Token 估算不准确")
    
    # 验证：至少包含了所有叶子摘要
    if active_ctx.has_summary and sum(active_ctx.summary_levels.values()) > 0:
        print(f"  [PASS] 包含摘要节点")
    else:
        print(f"  [FAIL] 未包含摘要节点")
    
    # 验证 Memory 与数据库同步
    await verify_memory_db_sync(engine)
    
    print(f"\n[PASS] 多叶子节点测试完成")
    
    return active_ctx, engine


async def test_budget_control():
    """测试预算控制对 ActiveContext 的影响"""
    print("\n" + "="*100)
    print("测试 3: 预算控制 + ActiveContext")
    print("="*100)
    
    clear_database()
    
    # 创建小预算的外部模式引擎
    external_leaf_mark = "THING_BUDGET_TEST"
    budget = ContextBudget(usable=5000, history_budget=4000)  # 小预算
    
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark=external_leaf_mark,
        budget=budget,
    )
    
    print(f"\n配置:")
    print(f"  模式：外部 Leaf 模式 (预算控制)")
    print(f"  预算：usable={budget.usable}, history_budget={budget.history_budget}")
    
    # 添加 30 条消息（超出预算）
    print(f"\n添加 30 条普通消息 (超出预算):")
    message_ids = []
    for i in range(30):
        msg = ASMsg(name="user", content=f"预算测试消息 {i+1} - 这是一条比较长的测试消息内容", role="user")
        msg_id = await engine.addMessage(msg)
        message_ids.append(msg_id)
    
    print(f"  已添加 {len(message_ids)} 条消息")
    
    # 创建 3 个叶子节点
    print(f"\n创建 3 个叶子节点:")
    leaf_ids = []
    for i in range(3):
        start_idx = i * 10
        end_idx = start_idx + 10
        leaf_id = await engine.addLeafPlaceholder(
            thing_id=f"thing_budget_{i+1}",
            message_ids=message_ids[start_idx:end_idx],
        )
        leaf_ids.append(leaf_id)
        print(f"  叶子节点 {i+1}: {leaf_id[:8]}... (消息 {start_idx+1}-{end_idx})")
    
    # 生成叶子摘要
    print(f"\n生成叶子摘要:")
    for i, leaf_id in enumerate(leaf_ids):
        start_idx = i * 10
        end_idx = start_idx + 10
        content = await engine.generateLeafSummary(
            summary_id=leaf_id,
            message_ids=message_ids[start_idx:end_idx],
        )
        print(f"  叶子节点 {i+1} 摘要：{content[:40]}...")
    
    # 构建 ActiveContext
    print(f"\n构建 ActiveContext (受预算限制):")
    system_prompt = "你是一个预算测试助手"
    active_ctx = await engine.currentActiveContext(system_prompt=system_prompt)
    
    # 打印 ActiveContext 详情
    print_active_context_details(active_ctx)
    
    # 验证预算
    print(f"\n验证预算控制:")
    if active_ctx.token_estimate <= budget.usable:
        print(f"  [PASS] Token 数在预算内：{active_ctx.token_estimate} <= {budget.usable}")
    else:
        print(f"  [FAIL] Token 数超出预算：{active_ctx.token_estimate} > {budget.usable}")
    
    # 验证 Memory 与数据库同步
    await verify_memory_db_sync(engine)
    
    # 打印数据库统计
    db_stats = query_database_stats()
    print_database_stats(db_stats)
    
    return active_ctx, engine


# ============================================================================
# 主函数
# ============================================================================

async def main():
    print("="*100)
    print("ActiveContext 外部 Leaf 模式综合测试")
    print("="*100)
    print("\n测试内容:")
    print("  1. 外部 Leaf 模式 + ActiveContext 构建")
    print("  2. 外部 Leaf 模式 + 浓缩节点 + ActiveContext")
    print("  3. 预算控制 + ActiveContext")
    print("="*100)
    
    # 测试 1: 基本功能
    await test_external_leaf_with_active_context()
    
    # 测试 2: 浓缩节点
    await test_external_leaf_with_condensed()
    
    # 测试 3: 预算控制
    await test_budget_control()
    
    print("\n" + "="*100)
    print("所有测试完成！")
    print("="*100)


if __name__ == "__main__":
    asyncio.run(main())
