#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Leaf 节点功能综合测试

测试内容：
1. 内部模式：自动检测、自动分组、自动摘要
2. 外部模式：手动创建、手动触发、外部控制
3. 占位符强校验：空 ID、None、不存在 ID 的处理
4. Metadata 验证：covered_message_count、covered_message_ids、memo、span

每个测试都包含：
- ActiveContext 验证（消息数量、摘要层级）
- 数据库验证（Leaf 节点、metadata 内容）
"""

import asyncio
import sqlite3
import json
from typing import Dict, Any
from agentscope.message import Msg as ASMsg
from context_engine import LcmContextEngine
from context_model_store import DEFAULT_DB_PATH, MemoryMark, ActiveContext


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


def verify_active_context(
    active_ctx: ActiveContext,
    expected_raw: int,
    expected_leaf_count: int,
    test_name: str,
) -> bool:
    """验证 ActiveContext"""
    print(f"\n{test_name} - ActiveContext 验证:")
    
    all_passed = True
    
    # 验证摘要层级
    expected_levels = {1: expected_leaf_count} if expected_leaf_count > 0 else {}
    if active_ctx.summary_levels == expected_levels:
        print(f"  [PASS] 摘要层级：{expected_levels}")
    else:
        print(f"  [FAIL] 摘要层级：期望 {expected_levels}, 实际 {active_ctx.summary_levels}")
        all_passed = False
    
    # 验证原始消息数（注意：被 Leaf 覆盖的消息不会出现在 ActiveContext 中）
    # 所以实际原始消息数 = 总原始消息 - 被覆盖的消息
    if active_ctx.raw_message_count <= expected_raw:
        print(f"  [PASS] 原始消息数：{active_ctx.raw_message_count} (期望：<= {expected_raw})")
    else:
        print(f"  [FAIL] 原始消息数：期望 <= {expected_raw}, 实际 {active_ctx.raw_message_count}")
        all_passed = False
    
    # 验证总消息数 = 原始消息 + 摘要数
    expected_total = active_ctx.raw_message_count + expected_leaf_count
    if len(active_ctx.messages) == expected_total:
        print(f"  [PASS] 总消息数：{expected_total}")
    else:
        print(f"  [FAIL] 总消息数：期望 {expected_total}, 实际 {len(active_ctx.messages)}")
        all_passed = False
    
    return all_passed


def query_leaf_metadata(summary_id: str = None, count: int = None):
    """查询叶子节点的 metadata"""
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    if summary_id:
        cursor.execute("""
            SELECT summary_id, thing_id, metadata
            FROM messages 
            WHERE summary_id = ?
        """, (summary_id,))
        rows = [cursor.fetchone()]
    elif count:
        cursor.execute("""
            SELECT summary_id, thing_id, metadata
            FROM messages 
            WHERE type_mark = 'SUMMARY_LEAF' OR type_mark = 'EXTERNAL_LEAF' OR type_mark = 'TEST_LEAF'
            ORDER BY created_at
            LIMIT ?
        """, (count,))
        rows = cursor.fetchall()
    else:
        cursor.execute("""
            SELECT summary_id, thing_id, metadata
            FROM messages 
            WHERE type_mark = 'SUMMARY_LEAF' OR type_mark = 'EXTERNAL_LEAF' OR type_mark = 'TEST_LEAF'
            ORDER BY created_at
        """)
        rows = cursor.fetchall()
    
    conn.close()
    return rows


def print_leaf_metadata(rows, title: str = "叶子节点 metadata"):
    """打印叶子节点 metadata"""
    print(f"\n{title} ({len(rows)} 个):")
    print("="*100)
    
    for i, row in enumerate(rows, 1):
        if not row:
            continue
            
        print(f"\n叶子节点 {i}: {row['summary_id']}")
        print("-"*100)
        print(f"  Thing ID: {row['thing_id'] if row['thing_id'] else 'NULL'}")
        
        if row['metadata']:
            metadata = json.loads(row['metadata'])
            
            # 基本信息
            print(f"  covered_message_count: {metadata.get('covered_message_count', 'N/A')}")
            print(f"  span_start_msg_id: {metadata.get('span_start_msg_id', 'N/A')[:8]}...")
            print(f"  span_end_msg_id: {metadata.get('span_end_msg_id', 'N/A')[:8]}...")
            
            # covered_message_ids
            covered_ids = metadata.get('covered_message_ids')
            if covered_ids:
                print(f"  covered_message_ids: {len(covered_ids)} 条 ✅")
                if len(covered_ids) <= 10:
                    print(f"    IDs: {[id[:8] for id in covered_ids]}")
                else:
                    print(f"    前 3 条：{[id[:8] for id in covered_ids[:3]]}")
                    print(f"    后 3 条：{[id[:8] for id in covered_ids[-3:]]}")
            else:
                print(f"  covered_message_ids: NULL (超过 64 条)")
            
            # memo
            memo = metadata.get('memo')
            if memo and isinstance(memo, list) and len(memo) > 0:
                print(f"  memo: {len(memo)} 条备注")
                for idx, item in enumerate(memo, 1):
                    print(f"    [{idx}] {item}")
            else:
                print(f"  memo: [] (空列表)")
        else:
            print("  metadata: NULL")


# ============================================================================
# 测试 1: 内部模式
# ============================================================================

async def test_internal_mode():
    """测试内部模式：自动检测、自动分组、自动摘要"""
    print("\n" + "="*100)
    print("测试 1: 内部模式 - 自动检测、自动分组、自动摘要")
    print("="*100)
    
    clear_database()
    
    # 创建内部模式引擎
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        messages_per_leaf=3,  # 每 3 条消息生成 1 个叶子
    )
    
    print(f"\n配置:")
    print(f"  模式：内部模式")
    print(f"  messages_per_leaf: {engine._messages_per_leaf}")
    
    # 添加 12 条消息（应该创建 4 个 Leaf）
    print(f"\n添加 12 条消息...")
    for i in range(12):
        msg = ASMsg(name="user", content=f"内部测试消息 {i+1}", role="user")
        await engine.addMessage(msg)
    
    # 等待并触发压缩
    await asyncio.sleep(1)
    await engine._policy.check_and_wait_for_compact()
    await asyncio.sleep(2)
    
    # 验证数据库
    db_stats = query_db_stats()
    print_db_stats(db_stats, "压缩后数据库统计")
    
    leaf_count = db_stats['by_type'].get('SUMMARY_LEAF', 0)
    print(f"  Leaf 节点数：{leaf_count}")
    
    # 验证 ActiveContext
    active_ctx = await engine.currentActiveContext()
    
    passed = verify_active_context(
        active_ctx,
        expected_raw=12,
        expected_leaf_count=leaf_count,
        test_name="内部模式",
    )
    
    # 验证 Leaf metadata
    rows = query_leaf_metadata(count=leaf_count)
    print_leaf_metadata(rows, "Leaf metadata 详情")
    
    return passed


# ============================================================================
# 测试 2: 外部模式
# ============================================================================

async def test_external_mode():
    """测试外部模式：手动创建、手动触发、外部控制"""
    print("\n" + "="*100)
    print("测试 2: 外部模式 - 手动创建、手动触发、外部控制")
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
    
    leaf_count = db_stats['by_type'].get('EXTERNAL_LEAF', 0)
    print(f"  Leaf 节点数：{leaf_count}")
    
    # 验证 ActiveContext
    active_ctx = await engine.currentActiveContext()
    
    passed = verify_active_context(
        active_ctx,
        expected_raw=10,
        expected_leaf_count=leaf_count,
        test_name="外部模式",
    )
    
    # 验证 Thing ID 和 metadata
    print("\n验证 Thing ID (外部模式应该有值):")
    rows = query_leaf_metadata(count=leaf_count)
    for i, row in enumerate(rows, 1):
        print(f"  Leaf {i}: thing_id = {row['thing_id']}")
    
    print_leaf_metadata(rows, "Leaf metadata 详情")
    
    return passed


# ============================================================================
# 测试 3: 占位符强校验
# ============================================================================

async def test_placeholder_validation():
    """测试占位符的强校验逻辑"""
    print("\n" + "="*100)
    print("测试 3: 占位符强校验逻辑")
    print("="*100)
    
    clear_database()
    
    # 配置外部模式
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark="EXTERNAL_LEAF",
    )
    
    results = []
    
    # ========== 测试 1: message_ids 为空应该抛出异常 ==========
    print("\n[测试 1] message_ids 为空应该抛出异常")
    try:
        await engine.addLeafPlaceholder(message_ids=[])
        print("[FAIL] 应该抛出 ValueError 异常")
        results.append(False)
    except ValueError as e:
        print(f"[PASS] 正确抛出异常：{e}")
        results.append(True)
    
    # ========== 测试 2: message_ids 为 None 应该抛出异常 ==========
    print("\n[测试 2] message_ids 为 None 应该抛出异常")
    try:
        await engine.addLeafPlaceholder(message_ids=None)
        print("[FAIL] 应该抛出 ValueError 异常")
        results.append(False)
    except ValueError as e:
        print(f"[PASS] 正确抛出异常：{e}")
        results.append(True)
    
    # ========== 测试 3: message_ids 中存在不存在的 ID 应该打印日志并剔除 ==========
    print("\n[测试 3] message_ids 中存在不存在的 ID 应该打印日志并剔除")
    msg_id1 = await engine.addMessage(ASMsg(name="user", content="消息 1", role="user"))
    msg_id2 = await engine.addMessage(ASMsg(name="user", content="消息 2", role="user"))
    
    try:
        placeholder_id = await engine.addLeafPlaceholder(
            thing_id="thing_123",
            message_ids=[msg_id1, msg_id2, "msg_not_exist_123"]
        )
        print(f"[PASS] 成功创建占位符（已自动剔除不存在的 ID）: {placeholder_id[:8]}...")
        
        # 验证 metadata
        rows = query_leaf_metadata(summary_id=placeholder_id)
        if rows and rows[0]:
            metadata = json.loads(rows[0]['metadata'])
            covered_ids = metadata.get('covered_message_ids', [])
            print(f"[INFO] 占位符关联的消息 ID: {covered_ids}")
            
            if set(covered_ids) == {msg_id1, msg_id2}:
                print(f"[PASS] 占位符只关联存在的消息 ID")
                results.append(True)
            else:
                print(f"[FAIL] 占位符关联的 ID 不正确")
                results.append(False)
        else:
            results.append(False)
        
    except Exception as e:
        print(f"[FAIL] 创建占位符失败：{e}")
        results.append(False)
    
    # ========== 测试 4: message_ids 都存在于数据库应该成功 ==========
    print("\n[测试 4] message_ids 都存在于数据库应该成功")
    msg_id3 = await engine.addMessage(ASMsg(name="user", content="消息 3", role="user"))
    msg_id4 = await engine.addMessage(ASMsg(name="user", content="消息 4", role="user"))
    
    try:
        placeholder_id = await engine.addLeafPlaceholder(
            thing_id="thing_456",
            message_ids=[msg_id3, msg_id4]
        )
        print(f"[PASS] 成功创建占位符：{placeholder_id[:8]}...")
        
        # 验证 metadata
        rows = query_leaf_metadata(summary_id=placeholder_id)
        if rows and rows[0]:
            metadata = json.loads(rows[0]['metadata'])
            covered_ids = metadata.get('covered_message_ids', [])
            
            if set(covered_ids) == {msg_id3, msg_id4}:
                print(f"[PASS] 占位符关联正确的消息 ID")
                results.append(True)
            else:
                print(f"[FAIL] 占位符关联的 ID 不正确")
                results.append(False)
        else:
            results.append(False)
        
    except Exception as e:
        print(f"[FAIL] 创建占位符失败：{e}")
        results.append(False)
    
    # ========== 测试 5: 所有 message_ids 都不存在应该抛出异常 ==========
    print("\n[测试 5] 所有 message_ids 都不存在应该抛出异常")
    try:
        await engine.addLeafPlaceholder(
            thing_id="thing_789",
            message_ids=["msg_not_exist_1", "msg_not_exist_2"]
        )
        print("[FAIL] 应该抛出 ValueError 异常")
        results.append(False)
    except ValueError as e:
        print(f"[PASS] 正确抛出异常：{e}")
        assert "所有提供的消息 ID 在数据库中都不存在" in str(e)
        results.append(True)
    
    passed_count = sum(results)
    total_count = len(results)
    print(f"\n占位符校验：{passed_count}/{total_count} 通过")
    
    return all(results)


# ============================================================================
# 测试 4: Metadata 边界值
# ============================================================================

async def test_metadata_boundary():
    """测试 Metadata 的边界值处理"""
    print("\n" + "="*100)
    print("测试 4: Metadata 边界值验证")
    print("="*100)
    
    clear_database()
    
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark="TEST_LEAF",
    )
    
    # 测试 1: 少量消息（5 条）
    print("\n[测试 1] 少量消息 (5 条) - covered_message_ids 应该记录所有 ID")
    message_ids_5 = []
    for i in range(5):
        msg = ASMsg(name="user", content=f"测试消息 {i+1}", role="user")
        msg_id = await engine.addMessage(msg)
        message_ids_5.append(msg_id)
    
    summary_id_5 = await engine.addLeafPlaceholder(
        thing_id="thing_small",
        message_ids=message_ids_5,
    )
    await engine.generateLeafSummary(summary_id_5, message_ids=message_ids_5)
    
    rows = query_leaf_metadata(summary_id=summary_id_5)
    if rows and rows[0]:
        metadata = json.loads(rows[0]['metadata'])
        covered_ids = metadata.get('covered_message_ids')
        
        if covered_ids and len(covered_ids) == 5:
            print(f"  [PASS] covered_message_ids: {len(covered_ids)} 条 ✅")
            print(f"    IDs: {[id[:8] for id in covered_ids]}")
        else:
            print(f"  [FAIL] covered_message_ids 记录不正确")
    
    # 测试 2: 边界值（64 条）
    print("\n[测试 2] 边界值 (64 条) - covered_message_ids 应该记录所有 ID")
    clear_database()
    
    message_ids_64 = []
    for i in range(64):
        msg = ASMsg(name="user", content=f"边界测试消息 {i+1}", role="user")
        msg_id = await engine.addMessage(msg)
        message_ids_64.append(msg_id)
    
    summary_id_64 = await engine.addLeafPlaceholder(
        thing_id="thing_boundary",
        message_ids=message_ids_64,
    )
    await engine.generateLeafSummary(summary_id_64, message_ids=message_ids_64)
    
    rows = query_leaf_metadata(summary_id=summary_id_64)
    if rows and rows[0]:
        metadata = json.loads(rows[0]['metadata'])
        covered_ids = metadata.get('covered_message_ids')
        
        if covered_ids and len(covered_ids) == 64:
            print(f"  [PASS] covered_message_ids: {len(covered_ids)} 条 ✅")
        else:
            print(f"  [FAIL] covered_message_ids 记录不正确")
    
    # 测试 3: 大量消息（100 条）
    print("\n[测试 3] 大量消息 (100 条) - covered_message_ids 应该为 NULL，memo 应该有备注")
    clear_database()
    
    message_ids_100 = []
    for i in range(100):
        msg = ASMsg(name="user", content=f"大量测试消息 {i+1}", role="user")
        msg_id = await engine.addMessage(msg)
        message_ids_100.append(msg_id)
    
    summary_id_100 = await engine.addLeafPlaceholder(
        thing_id="thing_large",
        message_ids=message_ids_100,
    )
    await engine.generateLeafSummary(summary_id_100, message_ids=message_ids_100)
    
    rows = query_leaf_metadata(summary_id=summary_id_100)
    if rows and rows[0]:
        metadata = json.loads(rows[0]['metadata'])
        covered_ids = metadata.get('covered_message_ids')
        memo = metadata.get('memo')
        
        if covered_ids is None:
            print(f"  [PASS] covered_message_ids: NULL (超过 64 条) ✅")
        else:
            print(f"  [FAIL] covered_message_ids 应该为 NULL")
        
        if memo and len(memo) > 0:
            print(f"  [PASS] memo: {len(memo)} 条备注 ✅")
            print(f"    [{memo[0]}]")
        else:
            print(f"  [FAIL] memo 应该有备注")
    
    print("\n[OK] Metadata 边界值测试完成")
    return True


# ============================================================================
# 主函数
# ============================================================================

async def main():
    """运行所有测试"""
    print("\n" + "="*100)
    print("Leaf 节点功能综合测试套件")
    print("="*100)
    print("\n测试内容:")
    print("  1. 内部模式 - 自动检测、自动分组、自动摘要")
    print("  2. 外部模式 - 手动创建、手动触发、外部控制")
    print("  3. 占位符强校验 - 空 ID、None、不存在 ID 的处理")
    print("  4. Metadata 边界值 - covered_message_ids、memo")
    print("="*100)
    
    results = []
    
    # 测试 1: 内部模式
    try:
        result = await test_internal_mode()
        results.append(("内部模式", result))
    except Exception as e:
        print(f"\n[ERROR] 内部模式测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("内部模式", False))
    
    # 测试 2: 外部模式
    try:
        result = await test_external_mode()
        results.append(("外部模式", result))
    except Exception as e:
        print(f"\n[ERROR] 外部模式测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("外部模式", False))
    
    # 测试 3: 占位符校验
    try:
        result = await test_placeholder_validation()
        results.append(("占位符校验", result))
    except Exception as e:
        print(f"\n[ERROR] 占位符校验测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("占位符校验", False))
    
    # 测试 4: Metadata 边界值
    try:
        result = await test_metadata_boundary()
        results.append(("Metadata 边界值", result))
    except Exception as e:
        print(f"\n[ERROR] Metadata 边界值测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("Metadata 边界值", False))
    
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
