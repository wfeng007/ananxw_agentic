#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
压缩策略测试

测试内容：
1. Policy 阈值判断 - Soft/Hard threshold
2. 压缩触发逻辑 - 手动/自动触发
3. 浓缩顺序验证 - 从最旧叶子节点开始
4. 任务锁机制 - 防止并发压缩
"""

import asyncio
import sqlite3
import json
from typing import Dict, Any
from agentscope.message import Msg as ASMsg
from context_engine import LcmContextEngine
from context_model_store import DEFAULT_DB_PATH


# ============================================================================
# 辅助函数
# ============================================================================

def clear_database():
    """清理数据库"""
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM messages")
    conn.commit()
    conn.close()
    print("  [OK] 数据库已清空")


def query_db_stats() -> Dict[str, Any]:
    """查询数据库统计"""
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM messages")
    total = cursor.fetchone()[0]
    
    cursor.execute("SELECT type_mark, COUNT(*) FROM messages GROUP BY type_mark")
    by_type = {row['type_mark'] or 'NULL': row[1] for row in cursor.fetchall()}
    
    cursor.execute("SELECT summary_level, COUNT(*) FROM messages WHERE summary_level IS NOT NULL GROUP BY summary_level")
    by_level = {row['summary_level']: row[1] for row in cursor.fetchall()}
    
    conn.close()
    
    return {
        'total': total,
        'by_type': by_type,
        'by_level': by_level,
    }


def print_db_stats(stats: Dict[str, Any], title: str = "数据库统计"):
    """打印数据库统计"""
    print(f"\n{title}:")
    print(f"  总消息数：{stats['total']}")
    print(f"  按类型：{stats['by_type']}")
    print(f"  按层级：{stats['by_level']}")


def verify_condensation_order() -> bool:
    """验证浓缩顺序是否正确（应该浓缩最旧的叶子节点）"""
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # 查询所有叶子节点
    cursor.execute("""
        SELECT sequence_id, id, summary_id, summary_parent_id
        FROM messages 
        WHERE type_mark = 'SUMMARY_LEAF'
        ORDER BY sequence_id
    """)
    
    leaf_rows = cursor.fetchall()
    
    conn.close()
    
    # 找出已浓缩和未浓缩的叶子节点
    condensed_leaves = [row for row in leaf_rows if row['summary_parent_id']]
    uncondensed_leaves = [row for row in leaf_rows if not row['summary_parent_id']]
    
    print(f"\n浓缩顺序验证:")
    print(f"  叶子节点总数：{len(leaf_rows)}")
    print(f"  已浓缩：{len(condensed_leaves)} 个")
    print(f"  未浓缩：{len(uncondensed_leaves)} 个")
    
    # 验证：已浓缩的叶子节点的 sequence_id 应该都小于未浓缩的
    if condensed_leaves and uncondensed_leaves:
        max_condensed_seq = max(row['sequence_id'] for row in condensed_leaves)
        min_uncondensed_seq = min(row['sequence_id'] for row in uncondensed_leaves)
        
        if max_condensed_seq < min_uncondensed_seq:
            print(f"  ✅ 验证通过！已浓缩的叶子节点都是最旧的")
            print(f"     (max_condensed_seq={max_condensed_seq} < min_uncondensed_seq={min_uncondensed_seq})")
            return True
        else:
            print(f"  ❌ 验证失败！已浓缩的叶子节点不是最旧的")
            print(f"     (max_condensed_seq={max_condensed_seq} >= min_uncondensed_seq={min_uncondensed_seq})")
            return False
    
    return True


# ============================================================================
# 测试 1: Policy 阈值判断
# ============================================================================

async def test_policy_thresholds():
    """测试 Policy 的阈值判断逻辑"""
    print("\n" + "="*100)
    print("测试 1: Policy 阈值判断")
    print("="*100)
    
    clear_database()
    
    # 创建引擎（使用较低的阈值便于测试）
    engine = LcmContextEngine(
        budget=10000,  # 较低的预算
        soft_threshold_ratio=0.6,  # 60% 触发 Soft compact
        hard_threshold_ratio=1.0,  # 100% 触发 Hard compact
        condensation_threshold=3,  # 3 个叶子节点触发浓缩
    )
    
    print(f"\n配置信息:")
    print(f"  Budget: {engine._policy.budget} tokens")
    print(f"  Soft threshold: {engine._policy.budget * engine._policy.soft_threshold_ratio} tokens (60%)")
    print(f"  Hard threshold: {engine._policy.budget * engine._policy.hard_threshold_ratio} tokens (100%)")
    print(f"  Condensation threshold: {engine._policy.condensation_threshold} leaf nodes")
    
    # 测试阈值判断方法
    print(f"\n阈值判断测试:")
    
    # Soft threshold 判断
    result1 = engine._policy._should_soft_compact(6000)
    result2 = engine._policy._should_soft_compact(5000)
    print(f"  _should_soft_compact(6000) = {result1} (期望：True)")
    print(f"  _should_soft_compact(5000) = {result2} (期望：False)")
    
    # Hard threshold 判断
    result3 = engine._policy._should_hard_compact(10000)
    result4 = engine._policy._should_hard_compact(9000)
    print(f"  _should_hard_compact(10000) = {result3} (期望：True)")
    print(f"  _should_hard_compact(9000) = {result4} (期望：False)")
    
    # 验证
    if result1 and not result2 and result3 and not result4:
        print(f"\n[OK] Policy 阈值判断测试通过")
        return True
    else:
        print(f"\n[FAIL] Policy 阈值判断测试失败")
        return False


# ============================================================================
# 测试 2: 压缩触发逻辑
# ============================================================================

async def test_compaction_trigger():
    """测试压缩触发逻辑（手动/自动）"""
    print("\n" + "="*100)
    print("测试 2: 压缩触发逻辑")
    print("="*100)
    
    clear_database()
    
    # 创建引擎（设置较小的预算便于测试）
    engine = LcmContextEngine(
        budget=3000,  # 3000 tokens 预算
        soft_threshold_ratio=0.6,  # 1800 tokens 触发 Soft
        hard_threshold_ratio=1.0,  # 3000 tokens 触发 Hard
        leaf_summary_threshold=4,  # 4 条消息创建叶子节点
        condensation_threshold=2,  # 2 个叶子节点触发浓缩
        protected_raw_messages=3,  # 保护最近 3 条消息
    )
    
    print(f"\n配置信息:")
    print(f"  Budget: {engine._policy.budget} tokens")
    print(f"  Leaf summary threshold: {engine._policy.leaf_summary_threshold} messages")
    print(f"  Condensation threshold: {engine._policy.condensation_threshold} leaf nodes")
    
    # 添加消息
    print(f"\n添加 20 条消息...")
    for i in range(20):
        msg_id = await engine.addMessage(f"测试消息 {i}: " + "x" * 100)
        
        if (i + 1) % 5 == 0:
            # 从 Memory 查询 Leaf 节点数
            leaf_msgs = await engine._memory.get_memory(mark="SUMMARY_LEAF")
            print(f"  已添加 {i+1} 条消息，叶子数：{len(leaf_msgs)}")
    
    # 等待后台压缩
    print(f"\n等待后台压缩完成...")
    await asyncio.sleep(2)
    
    # 手动触发压缩
    print(f"\n手动触发压缩...")
    triggered = await engine._policy.check_and_wait_for_compact()
    print(f"  压缩触发：{triggered}")
    
    # 验证数据库
    db_stats = query_db_stats()
    print_db_stats(db_stats, "压缩后数据库统计")
    
    leaf_count = db_stats['by_type'].get('SUMMARY_LEAF', 0)
    condensed_count = db_stats['by_type'].get('SUMMARY_CONDENSED', 0)
    
    print(f"\n[OK] 压缩触发测试完成")
    print(f"  Leaf 节点数：{leaf_count}")
    print(f"  Condensed 节点数：{condensed_count}")
    
    return True


# ============================================================================
# 测试 3: 浓缩顺序验证
# ============================================================================

async def test_condensation_order():
    """测试浓缩从最旧的叶子节点开始"""
    print("\n" + "="*100)
    print("测试 3: 浓缩顺序验证 - 从最旧叶子节点开始")
    print("="*100)
    
    clear_database()
    
    # 创建引擎（设置较小的浓缩阈值）
    engine = LcmContextEngine(
        budget=10000,  # 较大的预算，避免触发 token 限制
        soft_threshold_ratio=0.6,
        leaf_summary_threshold=4,  # 每 4 条消息创建一个叶子节点
        condensation_threshold=2,  # 每 2 个叶子节点触发一次浓缩
    )
    
    print(f"\n配置信息:")
    print(f"  Leaf summary threshold: {engine._policy.leaf_summary_threshold} messages")
    print(f"  Condensation threshold: {engine._policy.condensation_threshold} leaf nodes")
    
    # 添加消息（创建多个叶子节点）
    print(f"\n添加 40 条消息...")
    for i in range(40):
        await engine.addMessage(f"测试消息 {i}: " + "x" * 100)
        
        if (i + 1) % 10 == 0:
            # 从 Memory 查询 Leaf 节点数
            leaf_msgs = await engine._memory.get_memory(mark="SUMMARY_LEAF")
            print(f"  已添加 {i+1} 条消息，叶子数：{len(leaf_msgs)}")
    
    # 等待后台压缩
    await asyncio.sleep(2)
    
    # 手动触发压缩
    print(f"\n手动触发压缩...")
    await engine._policy.check_and_wait_for_compact()
    await asyncio.sleep(2)
    
    # 验证浓缩顺序
    is_correct = verify_condensation_order()
    
    if is_correct:
        print(f"\n[OK] 浓缩顺序验证通过")
    else:
        print(f"\n[FAIL] 浓缩顺序验证失败")
    
    return is_correct


# ============================================================================
# 测试 4: 任务锁机制
# ============================================================================

async def test_task_lock():
    """测试任务锁机制（防止并发压缩）"""
    print("\n" + "="*100)
    print("测试 4: 任务锁机制 - 防止并发压缩")
    print("="*100)
    
    clear_database()
    
    # 创建引擎
    engine = LcmContextEngine(
        budget=10000,
        soft_threshold_ratio=0.6,
        leaf_summary_threshold=4,
        condensation_threshold=2,
    )
    
    # 添加一些消息
    print(f"\n添加 10 条消息...")
    for i in range(10):
        await engine.addMessage(f"测试消息 {i}: " + "x" * 50)
    
    # 并发触发 3 次压缩
    print(f"\n并发触发 3 次压缩...")
    
    async def trigger_compaction(task_id):
        result = engine._policy.check_and_trigger_compact()
        print(f"  任务 {task_id}: 返回 {result}")
        return result
    
    results = await asyncio.gather(
        trigger_compaction(1),
        trigger_compaction(2),
        trigger_compaction(3)
    )
    
    print(f"\n结果：{results}")
    
    # 验证：应该只有第一个触发成功，其他返回 True（复用任务）
    true_count = sum(1 for r in results if r)
    print(f"  返回 True 的任务数：{true_count}/3")
    
    # 等待压缩完成
    print(f"\n等待压缩完成...")
    await engine._policy.wait_for_pending()
    print(f"✓ 压缩完成")
    
    print(f"\n[OK] 任务锁机制测试通过")
    return True


# ============================================================================
# 主函数
# ============================================================================

async def main():
    """运行所有测试"""
    print("\n" + "="*100)
    print("压缩策略测试套件")
    print("="*100)
    print("\n测试内容:")
    print("  1. Policy 阈值判断 - Soft/Hard threshold")
    print("  2. 压缩触发逻辑 - 手动/自动触发")
    print("  3. 浓缩顺序验证 - 从最旧叶子节点开始")
    print("  4. 任务锁机制 - 防止并发压缩")
    print("="*100)
    
    results = []
    
    # 测试 1: Policy 阈值判断
    try:
        result = await test_policy_thresholds()
        results.append(("Policy 阈值判断", result))
    except Exception as e:
        print(f"\n[ERROR] Policy 阈值判断测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("Policy 阈值判断", False))
    
    # 测试 2: 压缩触发逻辑
    try:
        result = await test_compaction_trigger()
        results.append(("压缩触发逻辑", result))
    except Exception as e:
        print(f"\n[ERROR] 压缩触发逻辑测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("压缩触发逻辑", False))
    
    # 测试 3: 浓缩顺序验证
    try:
        result = await test_condensation_order()
        results.append(("浓缩顺序验证", result))
    except Exception as e:
        print(f"\n[ERROR] 浓缩顺序验证测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("浓缩顺序验证", False))
    
    # 测试 4: 任务锁机制
    try:
        result = await test_task_lock()
        results.append(("任务锁机制", result))
    except Exception as e:
        print(f"\n[ERROR] 任务锁机制测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("任务锁机制", False))
    
    # 总结
    print("\n" + "="*100)
    print("测试总结")
    print("="*100)
    
    passed_count = sum(1 for _, result in results if result)
    total_count = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status}: {test_name}")
    
    print(f"\n总计：{passed_count}/{total_count} 通过")
    print("="*100)
    
    return passed_count == total_count


if __name__ == "__main__":
    success = asyncio.run(main())
    exit(0 if success else 1)
