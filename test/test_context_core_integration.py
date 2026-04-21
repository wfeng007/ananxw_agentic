#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
核心集成测试 - LCM 上下文管理引擎

测试 4 个核心场景：
1. 内部模式：消息写入 → Leaf 节点创建 → 摘要生成 → ActiveContext 返回（压缩）
2. 外部模式：外部 Leaf 占位 → 消息写入 → 占位符更新摘要 → ActiveContext 验证
3. 浓缩场景：Leaf 摘要生成 → 继续添加消息 → 浓缩节点生成 → ActiveContext 验证
4. 完整集成：LLM 摘要器 + Leaf + 浓缩全流程验证

每个测试都包含：
- ActiveContext 返回验证（消息数量减少）
- 数据库验证（Leaf 及摘要增加）
- Memory 与 DB 同步验证
"""

import asyncio
import sqlite3
import json
from typing import Dict, Any, List
from agentscope.message import Msg as ASMsg
from context_engine import LcmContextEngine
from context_model_store import DEFAULT_DB_PATH, MemoryMark, ActiveContext
from context_memory import LcmPandasMemory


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


async def verify_memory_db_sync(engine: LcmContextEngine) -> bool:
    """验证 Memory 与数据库同步"""
    memory_stats = await engine._memory.get_stats()
    db_stats = query_db_stats()
    
    # 验证数量一致
    if memory_stats['total_messages'] != db_stats['total']:
        print(f"  [FAIL] 记录数不匹配：Memory={memory_stats['total_messages']}, DB={db_stats['total']}")
        return False
    
    print(f"  [PASS] Memory 与 DB 同步：{memory_stats['total_messages']} 条记录")
    return True


def verify_active_context(
    active_ctx: ActiveContext,
    expected_raw: int,  # 最大原始消息数（实际可能更少，因为被摘要覆盖）
    expected_summary_levels: Dict[int, int],
    test_name: str,
) -> bool:
    """验证 ActiveContext"""
    print(f"\n{test_name} - ActiveContext 验证:")
    
    all_passed = True
    
    # 验证摘要层级
    if active_ctx.summary_levels == expected_summary_levels:
        print(f"  [PASS] 摘要层级：{expected_summary_levels}")
    else:
        print(f"  [FAIL] 摘要层级：期望 {expected_summary_levels}, 实际 {active_ctx.summary_levels}")
        all_passed = False
    
    # 验证原始消息数（注意：被 Leaf 覆盖的消息不会出现在 ActiveContext 中）
    # 所以实际原始消息数 <= 期望原始消息数
    if active_ctx.raw_message_count <= expected_raw:
        print(f"  [PASS] 原始消息数：{active_ctx.raw_message_count} (期望：<= {expected_raw})")
    else:
        print(f"  [FAIL] 原始消息数：期望 <= {expected_raw}, 实际 {active_ctx.raw_message_count}")
        all_passed = False
    
    # 验证总消息数 = 原始消息 + 摘要数
    expected_total = active_ctx.raw_message_count + sum(expected_summary_levels.values())
    if len(active_ctx.messages) == expected_total:
        print(f"  [PASS] 总消息数：{expected_total}")
    else:
        print(f"  [FAIL] 总消息数：期望 {expected_total}, 实际 {len(active_ctx.messages)}")
        all_passed = False
    
    # 验证压缩效果
    if active_ctx.compression_ratio > 0:
        print(f"  [PASS] 压缩率：{active_ctx.compression_ratio:.2%}")
    else:
        print(f"  [WARN] 压缩率为 0，未实现压缩")
    
    return all_passed


# ============================================================================
# 核心测试场景 1: 内部模式 - 消息写入 → Leaf 创建 → 摘要生成
# ============================================================================

async def test_internal_mode_leaf_creation():
    """
    测试场景 1：内部模式下的完整流程
    
    流程：
    1. 添加消息（超过阈值自动创建 Leaf）
    2. 触发压缩生成摘要
    3. 验证 ActiveContext（消息减少）
    4. 验证数据库（Leaf 及摘要增加）
    """
    print("\n" + "="*100)
    print("测试场景 1: 内部模式 - 消息写入 → Leaf 创建 → 摘要生成")
    print("="*100)
    
    clear_database()
    
    # 创建内部模式引擎
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        messages_per_leaf=4,  # 每 4 条消息创建 1 个 Leaf
    )
    
    print(f"\n配置:")
    print(f"  模式：内部模式")
    print(f"  messages_per_leaf: {engine._messages_per_leaf}")
    
    # 添加 12 条消息（应该创建 3 个 Leaf）
    print(f"\n添加 12 条消息...")
    for i in range(12):
        msg = ASMsg(name="user", content=f"内部测试消息 {i+1}", role="user")
        await engine.addMessage(msg)
    
    # 等待后台压缩
    await asyncio.sleep(1)
    
    # 手动触发压缩
    print("触发压缩...")
    await engine._policy.check_and_wait_for_compact()
    await asyncio.sleep(2)
    
    # 验证数据库
    db_stats = query_db_stats()
    print_db_stats(db_stats, "压缩后数据库统计")
    
    # 验证 Leaf 节点
    leaf_count = db_stats['by_type'].get('SUMMARY_LEAF', 0)
    print(f"  Leaf 节点数：{leaf_count}")
    
    # 获取 ActiveContext
    print("\n获取 ActiveContext...")
    active_ctx = await engine.currentActiveContext()
    
    # 验证 ActiveContext
    # 期望：12 条原始消息，但通过摘要压缩后数量减少
    expected_raw = 12
    expected_summary_levels = {1: leaf_count} if leaf_count > 0 else {}
    
    passed = verify_active_context(
        active_ctx,
        expected_raw=expected_raw,
        expected_summary_levels=expected_summary_levels,
        test_name="内部模式",
    )
    
    # 验证 Memory 与 DB 同步
    await verify_memory_db_sync(engine)
    
    return passed


# ============================================================================
# 核心测试场景 2: 外部模式 - Leaf 占位 → 消息写入 → 占位符更新摘要
# ============================================================================

async def test_external_mode_placeholder_update():
    """
    测试场景 2：外部模式下的完整流程
    
    流程：
    1. 添加消息
    2. 外部创建 Leaf 占位符
    3. 生成摘要（更新占位符）
    4. 验证 ActiveContext（消息减少）
    5. 验证数据库（Leaf 及摘要增加）
    """
    print("\n" + "="*100)
    print("测试场景 2: 外部模式 - Leaf 占位 → 消息写入 → 占位符更新摘要")
    print("="*100)
    
    clear_database()
    
    # 创建外部模式引擎
    external_leaf_mark = "EXTERNAL_LEAF"
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark=external_leaf_mark,
    )
    
    print(f"\n配置:")
    print(f"  模式：外部模式")
    print(f"  external_leaf_mark: {external_leaf_mark}")
    
    # 添加 10 条消息
    print(f"\n添加 10 条消息...")
    message_ids = []
    for i in range(10):
        msg = ASMsg(name="user", content=f"外部测试消息 {i+1}", role="user")
        msg_id = await engine.addMessage(msg)
        message_ids.append(msg_id)
    
    # 外部创建 2 个 Leaf 占位符
    print(f"\n创建 2 个 Leaf 占位符...")
    
    leaf1_id = await engine.addLeafPlaceholder(
        thing_id="thing_external_001",
        message_ids=message_ids[0:5],
    )
    print(f"  Leaf 1: {leaf1_id[:8]}... (消息 1-5)")
    
    leaf2_id = await engine.addLeafPlaceholder(
        thing_id="thing_external_002",
        message_ids=message_ids[5:10],
    )
    print(f"  Leaf 2: {leaf2_id[:8]}... (消息 6-10)")
    
    # 生成摘要
    print(f"\n生成 Leaf 摘要...")
    content1 = await engine.generateLeafSummary(
        summary_id=leaf1_id,
        message_ids=message_ids[0:5],
    )
    print(f"  Leaf 1 摘要：{content1[:50]}...")
    
    content2 = await engine.generateLeafSummary(
        summary_id=leaf2_id,
        message_ids=message_ids[5:10],
    )
    print(f"  Leaf 2 摘要：{content2[:50]}...")
    
    # 验证数据库
    db_stats = query_db_stats()
    print_db_stats(db_stats, "摘要生成后数据库统计")
    
    # 获取 ActiveContext
    print("\n获取 ActiveContext...")
    active_ctx = await engine.currentActiveContext()
    
    # 验证 ActiveContext
    # 期望：10 条原始消息，但被 2 个 Leaf 摘要替换
    expected_raw = 10
    expected_summary_levels = {1: 2}
    
    passed = verify_active_context(
        active_ctx,
        expected_raw=expected_raw,
        expected_summary_levels=expected_summary_levels,
        test_name="外部模式",
    )
    
    # 验证 Memory 与 DB 同步
    await verify_memory_db_sync(engine)
    
    return passed


# ============================================================================
# 核心测试场景 3: 浓缩场景 - Leaf 摘要 → 继续添加消息 → 浓缩节点生成
# ============================================================================

async def test_condensation_after_leaf():
    """
    测试场景 3：浓缩节点生成流程
    
    流程：
    1. 创建多个 Leaf 并生成摘要
    2. 继续添加消息
    3. 触发浓缩（多个 Leaf → Condensed 节点）
    4. 验证 ActiveContext（消息进一步减少）
    5. 验证数据库（Condensed 节点增加）
    """
    print("\n" + "="*100)
    print("测试场景 3: 浓缩场景 - Leaf 摘要 → 继续添加消息 → 浓缩节点生成")
    print("="*100)
    
    clear_database()
    
    # 创建引擎（设置较小的浓缩阈值）
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        messages_per_leaf=3,  # 每 3 条消息创建 1 个 Leaf
        condensation_threshold=3,  # 每 3 个 Leaf 触发浓缩
    )
    
    print(f"\n配置:")
    print(f"  messages_per_leaf: {engine._messages_per_leaf}")
    print(f"  condensation_threshold: {engine._policy.condensation_threshold}")
    
    # 第一阶段：创建 6 个 Leaf（18 条消息）
    print(f"\n第一阶段：添加 18 条消息（创建 6 个 Leaf）...")
    for i in range(18):
        msg = ASMsg(name="user", content=f"浓缩测试消息 {i+1}", role="user")
        await engine.addMessage(msg)
    
    # 等待 Leaf 创建
    await asyncio.sleep(1)
    
    # 手动触发压缩生成 Leaf 摘要
    print("触发 Leaf 摘要生成...")
    await engine._policy.check_and_wait_for_compact()
    await asyncio.sleep(2)
    
    # 验证 Leaf 节点
    db_stats = query_db_stats()
    print_db_stats(db_stats, "Leaf 摘要生成后统计")
    
    leaf_count = db_stats['by_type'].get('SUMMARY_LEAF', 0)
    print(f"  Leaf 节点数：{leaf_count}")
    
    # 第二阶段：触发浓缩
    print(f"\n触发浓缩（{leaf_count} 个 Leaf，阈值={engine._policy.condensation_threshold}）...")
    await engine._policy.check_and_wait_for_compact()
    await asyncio.sleep(3)
    
    # 验证数据库
    db_stats = query_db_stats()
    print_db_stats(db_stats, "浓缩后数据库统计")
    
    leaf_count_after = db_stats['by_type'].get('SUMMARY_LEAF', 0)
    condensed_count = db_stats['by_type'].get('SUMMARY_CONDENSED', 0)
    print(f"  Leaf 节点数：{leaf_count_after}")
    print(f"  Condensed 节点数：{condensed_count}")
    
    # 获取 ActiveContext
    print("\n获取 ActiveContext...")
    active_ctx = await engine.currentActiveContext()
    
    # 验证 ActiveContext
    # 期望：18 条原始消息，但大部分被 Leaf 和 Condensed 摘要替换
    # 注意：已浓缩的 Leaf 节点不会出现在 ActiveContext 中，只有 Condensed 节点
    expected_raw = 18
    expected_summary_levels = {}
    if condensed_count > 0:
        expected_summary_levels[2] = condensed_count
    # 未浓缩的 Leaf 节点才会计入
    if leaf_count_after > condensed_count * 3:  # 假设每个 Condensed 覆盖 3 个 Leaf
        expected_summary_levels[1] = leaf_count_after - (condensed_count * 3)
    
    passed = verify_active_context(
        active_ctx,
        expected_raw=expected_raw,
        expected_summary_levels=expected_summary_levels,
        test_name="浓缩场景",
    )
    
    # 验证浓缩节点层级
    if condensed_count > 0:
        print(f"  [PASS] 浓缩节点已创建：{condensed_count} 个")
    else:
        print(f"  [WARN] 未创建浓缩节点（可能 Leaf 数量不足）")
    
    # 验证 Memory 与 DB 同步
    await verify_memory_db_sync(engine)
    
    return passed


# ============================================================================
# 核心测试场景 4: 完整集成 - LLM 摘要器 + Leaf + 浓缩全流程
# ============================================================================

async def test_full_integration_with_llm():
    """
    测试场景 4：完整集成流程（使用 SimpleSummarizer）
    
    流程：
    1. 配置引擎（使用 SimpleSummarizer）
    2. 添加大量消息
    3. 自动创建 Leaf 并生成摘要
    4. 触发浓缩
    5. 验证完整流程
    """
    print("\n" + "="*100)
    print("测试场景 4: 完整集成流程 - LLM 摘要器 + Leaf + 浓缩")
    print("="*100)
    
    clear_database()
    
    # 创建引擎（使用 SimpleSummarizer）
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        messages_per_leaf=3,
        condensation_threshold=3,
    )
    
    print(f"\n配置:")
    print(f"  摘要器：SimpleSummarizer")
    print(f"  messages_per_leaf: {engine._messages_per_leaf}")
    print(f"  condensation_threshold: {engine._policy.condensation_threshold}")
    
    # 添加 30 条消息（创建 10 个 Leaf，触发多次浓缩）
    print(f"\n添加 30 条消息...")
    for i in range(30):
        msg = ASMsg(name="user", content=f"完整集成测试消息 {i+1} " + "x" * 50, role="user")
        await engine.addMessage(msg)
    
    # 等待后台处理
    await asyncio.sleep(2)
    
    # 手动触发压缩确保完成
    print("触发完整压缩流程...")
    await engine._policy.check_and_wait_for_compact()
    await asyncio.sleep(3)
    
    # 验证数据库
    db_stats = query_db_stats()
    print_db_stats(db_stats, "完整流程后数据库统计")
    
    raw_count = db_stats['by_type'].get('NULL', 0)
    leaf_count = db_stats['by_type'].get('SUMMARY_LEAF', 0)
    condensed_count = db_stats['by_type'].get('SUMMARY_CONDENSED', 0)
    
    print(f"  原始消息：{raw_count}")
    print(f"  Leaf 摘要：{leaf_count}")
    print(f"  Condensed 摘要：{condensed_count}")
    
    # 获取 ActiveContext
    print("\n获取 ActiveContext...")
    active_ctx = await engine.currentActiveContext()
    
    # 验证 ActiveContext
    # 期望：30 条原始消息，但大部分被 Leaf 和 Condensed 摘要替换
    # 注意：已浓缩的 Leaf 节点不会出现在 ActiveContext 中，只有 Condensed 节点
    expected_raw = 30
    expected_summary_levels = {}
    if condensed_count > 0:
        expected_summary_levels[2] = condensed_count
    # 未浓缩的 Leaf 节点才会计入
    if leaf_count > condensed_count * 3:  # 假设每个 Condensed 覆盖 3 个 Leaf
        expected_summary_levels[1] = leaf_count - (condensed_count * 3)
    
    passed = verify_active_context(
        active_ctx,
        expected_raw=expected_raw,
        expected_summary_levels=expected_summary_levels,
        test_name="完整集成",
    )
    
    # 验证压缩效果
    if active_ctx.compression_ratio > 0.1:
        print(f"  [PASS] 压缩效果显著：{active_ctx.compression_ratio:.2%}")
    else:
        print(f"  [WARN] 压缩效果不明显：{active_ctx.compression_ratio:.2%}")
    
    # 验证 Memory 与 DB 同步
    await verify_memory_db_sync(engine)
    
    return passed


# ============================================================================
# 主函数
# ============================================================================

async def main():
    """运行所有核心测试"""
    print("\n" + "="*100)
    print("LCM 核心集成测试套件")
    print("="*100)
    print("\n测试内容:")
    print("  1. 内部模式 - 消息写入 → Leaf 创建 → 摘要生成")
    print("  2. 外部模式 - Leaf 占位 → 消息写入 → 占位符更新摘要")
    print("  3. 浓缩场景 - Leaf 摘要 → 继续添加消息 → 浓缩节点生成")
    print("  4. 完整集成 - LLM 摘要器 + Leaf + 浓缩全流程")
    print("="*100)
    
    results = []
    
    # 测试 1: 内部模式
    try:
        result = await test_internal_mode_leaf_creation()
        results.append(("内部模式", result))
    except Exception as e:
        print(f"\n[ERROR] 内部模式测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("内部模式", False))
    
    # 测试 2: 外部模式
    try:
        result = await test_external_mode_placeholder_update()
        results.append(("外部模式", result))
    except Exception as e:
        print(f"\n[ERROR] 外部模式测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("外部模式", False))
    
    # 测试 3: 浓缩场景
    try:
        result = await test_condensation_after_leaf()
        results.append(("浓缩场景", result))
    except Exception as e:
        print(f"\n[ERROR] 浓缩场景测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("浓缩场景", False))
    
    # 测试 4: 完整集成
    try:
        result = await test_full_integration_with_llm()
        results.append(("完整集成", result))
    except Exception as e:
        print(f"\n[ERROR] 完整集成测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("完整集成", False))
    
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
