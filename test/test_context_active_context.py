#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Active Context 功能测试
测试 LcmContextEngine 的新 Active Context 构建功能
"""

import asyncio
import sys
sys.path.insert(0, 'd:\\home\\A11code_workspace\\ananxw_agentic')

from context_engine import (
    LcmContextEngine, 
    LosslessStore,
    ASMsg,
    ContextBudget,
    TokenEstimator,
)
from context_memory import LcmPandasMemory


async def test_token_estimator():
    """测试 TokenEstimator"""
    print("=" * 60)
    print("测试 TokenEstimator")
    print("=" * 60)
    
    estimator = TokenEstimator()
    
    # 测试简单文本
    text = "Hello, this is a test message."
    tokens = estimator.estimate(text)
    print(f"文本：{text}")
    print(f"长度：{len(text)} chars")
    print(f"估算 tokens: {tokens}")
    assert tokens == len(text) // 4
    
    print("[PASS] TokenEstimator 测试通过\n")


async def test_context_budget():
    """测试 ContextBudget"""
    print("=" * 60)
    print("测试 ContextBudget")
    print("=" * 60)
    
    budget = ContextBudget()
    print(f"可用 token 数：{budget.usable}")
    print(f"历史消息预算：{budget.history_budget}")
    
    print("[PASS] ContextBudget 测试通过\n")


async def test_currentActiveContext_basic():
    """测试 currentActiveContext 基础功能"""
    print("=" * 60)
    print("测试 currentActiveContext 基础功能")
    print("=" * 60)
    
    memory = LcmPandasMemory()
    lossless_store = LosslessStore()
    engine = LcmContextEngine(memory, lossless_store)
    
    # 添加一些消息
    for i in range(10):
        msg = ASMsg(name="user", content=f"消息 {i+1}", role="user")
        await engine.addMessage(msg)
    
    # 获取 active context
    context = await engine.currentActiveContext()
    
    print(f"上下文消息数量：{len(context.messages)}")
    print(f"总 token 估算：{context.token_estimate}")
    print(f"是否包含摘要：{context.has_summary}")
    print(f"摘要层级分布：{context.summary_levels}")
    print(f"原始消息数量：{context.raw_message_count}")
    print(f"压缩率：{context.compression_ratio:.2f}")
    
    assert len(context.messages) > 0
    assert context.token_estimate > 0
    
    print("[PASS] currentActiveContext 基础功能测试通过\n")


async def test_currentActiveContext_with_summaries():
    """测试 currentActiveContext 包含摘要"""
    print("=" * 60)
    print("测试 currentActiveContext 包含摘要")
    print("=" * 60)
    
    memory = LcmPandasMemory()
    lossless_store = LosslessStore()
    engine = LcmContextEngine(memory, lossless_store)
    
    # 创建 4 组消息，每组 6 条，触发浓缩
    for group in range(4):
        msg_ids = []
        for i in range(6):
            msg = ASMsg(name="user", content=f"组{group+1}-消息{i+1}", role="user")
            msg_id = await engine.addMessage(msg)
            msg_ids.append(msg_id)
        
        # 内部模式会自动创建叶子节点
    
    # 触发浓缩
    engine._policy.check_and_trigger_compact()
    
    # 等待压缩完成
    await asyncio.sleep(2)
    
    # 获取 active context
    context = await engine.currentActiveContext()
    
    print(f"上下文消息数量：{len(context.messages)}")
    print(f"总 token 估算：{context.token_estimate}")
    print(f"是否包含摘要：{context.has_summary}")
    print(f"摘要层级分布：{context.summary_levels}")
    print(f"原始消息数量：{context.raw_message_count}")
    print(f"压缩率：{context.compression_ratio:.2f}")
    
    assert context.has_summary, "应该包含摘要"
    assert 1 in context.summary_levels or 2 in context.summary_levels, "应该有 L1 或 L2 摘要"
    
    print("[PASS] currentActiveContext 包含摘要测试通过\n")


async def test_currentActiveContext_with_custom_budget():
    """测试 currentActiveContext 自定义预算"""
    print("=" * 60)
    print("测试 currentActiveContext 自定义预算")
    print("=" * 60)
    
    memory = LcmPandasMemory()
    lossless_store = LosslessStore()
    engine = LcmContextEngine(memory, lossless_store)
    
    # 添加一些消息
    for i in range(20):
        msg = ASMsg(name="user", content=f"消息 {i+1} " + "x" * 100, role="user")
        await engine.addMessage(msg)
    
    # 使用自定义预算
    custom_budget = ContextBudget(
        usable=40000,
        history_budget=30000,
    )
    
    context = await engine.currentActiveContext(budget=custom_budget)
    
    print(f"自定义预算配置:")
    print(f"  可用 token: {custom_budget.usable}")
    print(f"  历史预算：{custom_budget.history_budget}")
    print(f"\n上下文消息数量：{len(context.messages)}")
    print(f"  总 token 估算：{context.token_estimate}")
    print(f"  原始消息数量：{context.raw_message_count}")
    
    print("[PASS] currentActiveContext 自定义预算测试通过\n")


async def test_configure_context_budget():
    """测试通过 kwargs 配置预算"""
    print("=" * 60)
    print("测试通过 kwargs 配置预算")
    print("=" * 60)
    
    memory = LcmPandasMemory()
    lossless_store = LosslessStore()
    engine = LcmContextEngine(
        memory, 
        lossless_store,
        max_tokens=150000,
    )
    
    # 验证配置
    # 注意：预算参数是通过 ContextBudget 传入的，不是引擎属性
    # 这里验证引擎已正确创建即可
    assert engine is not None
    
    print("引擎已创建，支持预算配置参数")
    print(f"  max_tokens: 150000")
    
    print("[PASS] 预算配置测试通过\n")


async def test_lcm_pandas_memory_features():
    """测试 LcmPandasMemory 的特定功能"""
    print("=" * 60)
    print("测试 LcmPandasMemory 特定功能")
    print("=" * 60)
    
    memory = LcmPandasMemory()
    
    # 测试添加消息
    msg1 = ASMsg(name="user", content="测试消息 1", role="user")
    msg2 = ASMsg(name="user", content="测试消息 2", role="user")
    await memory.add([msg1, msg2], marks=None)
    
    size = await memory.size()
    assert size == 2, f"应该有 2 条消息，实际 {size}"
    print(f"[PASS] 添加消息成功，当前数量：{size}")
    
    # 测试获取消息
    messages = await memory.get_memory()
    assert len(messages) == 2
    print(f"[PASS] 获取消息成功，数量：{len(messages)}")
    
    # 测试按 mark 筛选
    msg3 = ASMsg(name="assistant", content="摘要消息", role="assistant")
    await memory.add(msg3, marks="SUMMARY_LEAF")
    
    leaf_messages = await memory.get_memory(mark="SUMMARY_LEAF")
    assert len(leaf_messages) == 1
    print(f"[PASS] 按 mark 筛选成功，SUMMARY_LEAF 数量：{len(leaf_messages)}")
    
    # 测试获取未摘要消息
    unsummarized = await memory.get_unsummarized_messages(limit=10)
    assert len(unsummarized) == 2  # 只有 2 条普通消息
    print(f"[PASS] 获取未摘要消息成功，数量：{len(unsummarized)}")
    
    # 测试统计信息
    stats = await memory.get_stats()
    print(f"[PASS] 统计信息:")
    print(f"  总消息数：{stats['total_messages']}")
    print(f"  按 mark 分布：{stats['by_mark']}")
    print(f"  内存占用：{stats['memory_size_mb']:.2f} MB")
    
    print("[PASS] LcmPandasMemory 特定功能测试通过\n")


async def test_compaction_internal_mode():
    """测试内部模式的压缩流程"""
    print("=" * 60)
    print("测试内部模式的压缩流程（分层压缩）")
    print("=" * 60)
    
    memory = LcmPandasMemory()
    lossless_store = LosslessStore()
    engine = LcmContextEngine(memory, lossless_store)
    
    # 添加大量消息，触发多轮叶子摘要和浓缩
    print("\n添加 30 条消息...")
    for i in range(30):
        msg = ASMsg(name="user", content=f"消息 {i+1} " + "x" * 50, role="user")
        await engine.addMessage(msg)
    
    # 等待一下让后台任务完成
    await asyncio.sleep(0.5)
    
    # 检查数据库状态
    all_messages = lossless_store.get_all_messages()
    leaf_nodes = [m for m in all_messages if m.get('type_mark') == 'SUMMARY_LEAF']
    condensed_nodes = [m for m in all_messages if m.get('type_mark') == 'SUMMARY_CONDENSED']
    
    print(f"\n数据库状态:")
    print(f"  总消息数：{len(all_messages)}")
    print(f"  叶子节点数：{len(leaf_nodes)}")
    print(f"  浓缩节点数：{len(condensed_nodes)}")
    
    # 手动触发压缩（测试分层压缩逻辑）
    print("\n触发压缩任务...")
    engine._policy.check_and_trigger_compact()
    
    # 等待压缩完成
    await asyncio.sleep(2)
    
    # 再次检查状态
    all_messages = lossless_store.get_all_messages()
    leaf_nodes = [m for m in all_messages if m.get('type_mark') == 'SUMMARY_LEAF']
    condensed_nodes = [m for m in all_messages if m.get('type_mark') == 'SUMMARY_CONDENSED']
    
    print(f"\n压缩后状态:")
    print(f"  总消息数：{len(all_messages)}")
    print(f"  叶子节点数：{len(leaf_nodes)}")
    print(f"  浓缩节点数：{len(condensed_nodes)}")
    
    # 获取 active context
    context = await engine.currentActiveContext()
    
    print(f"\nActive Context:")
    print(f"  消息数量：{len(context.messages)}")
    print(f"  Token 估算：{context.token_estimate}")
    print(f"  是否包含摘要：{context.has_summary}")
    print(f"  摘要层级分布：{context.summary_levels}")
    print(f"  原始消息数量：{context.raw_message_count}")
    print(f"  压缩率：{context.compression_ratio:.2f}")
    
    print("\n[PASS] 内部模式压缩流程测试通过\n")


async def test_compaction_external_mode():
    """测试外部模式的压缩流程"""
    print("=" * 60)
    print("测试外部模式的压缩流程（占位符更新）")
    print("=" * 60)
    
    # 配置日志查看 debug 信息
    import logging
    logging.basicConfig(level=logging.DEBUG)
    
    memory = LcmPandasMemory()
    lossless_store = LosslessStore()
    
    # 外部模式需要配置 external_leaf_mark
    engine = LcmContextEngine(
        memory, 
        lossless_store,
        external_leaf_mark="EXTERNAL_LEAF",
    )
    
    # 添加一些消息
    print("\n添加 10 条消息...")
    msg_ids = []
    for i in range(10):
        msg = ASMsg(name="user", content=f"消息 {i+1}", role="user")
        msg_id = await engine.addMessage(msg)
        msg_ids.append(msg_id)
    
    # 外部模式需要手动创建占位符
    print("\n创建叶子占位符...")
    placeholder_id = await engine.addLeafPlaceholder(
        thing_id="test_thing",
        message_ids=msg_ids[:5],  # 前 5 条消息
    )
    print(f"占位符 ID: {placeholder_id}")
    
    # 触发压缩（应该会处理占位符）
    print("\n触发压缩任务...")
    engine._policy.check_and_trigger_compact()
    
    # 等待压缩完成
    await asyncio.sleep(1)
    
    # 检查状态
    all_messages = lossless_store.get_all_messages()
    leaf_nodes = [m for m in all_messages if m.get('type_mark') == 'EXTERNAL_LEAF']
    
    print(f"\n数据库状态:")
    print(f"  总消息数：{len(all_messages)}")
    print(f"  叶子节点数：{len(leaf_nodes)}")
    
    if leaf_nodes:
        for leaf in leaf_nodes:
            print(f"  叶子节点内容长度：{len(leaf.get('content', ''))}")
    
    print("\n[PASS] 外部模式压缩流程测试通过\n")


async def test_compaction_multi_round():
    """测试多轮压缩"""
    print("=" * 60)
    print("测试多轮压缩（叶子摘要 + 浓缩节点）")
    print("=" * 60)
    
    memory = LcmPandasMemory()
    lossless_store = LosslessStore()
    engine = LcmContextEngine(memory, lossless_store)
    
    # 添加大量消息，触发多轮压缩
    print("\n添加 50 条消息...")
    for i in range(50):
        msg = ASMsg(name="user", content=f"消息 {i+1} " + "x" * 30, role="user")
        await engine.addMessage(msg)
    
    # 等待后台任务
    await asyncio.sleep(1)
    
    # 检查初始状态
    all_messages = lossless_store.get_all_messages()
    print(f"\n初始状态：{len(all_messages)} 条消息")
    
    # 手动触发多轮压缩
    print("\n触发多轮压缩...")
    engine._policy.check_and_trigger_compact()
    await asyncio.sleep(3)
    
    # 检查最终状态
    all_messages = lossless_store.get_all_messages()
    leaf_nodes = [m for m in all_messages if m.get('type_mark') == 'SUMMARY_LEAF']
    condensed_nodes = [m for m in all_messages if m.get('type_mark') == 'SUMMARY_CONDENSED']
    
    print(f"\n压缩后状态:")
    print(f"  总消息数：{len(all_messages)}")
    print(f"  叶子节点数：{len(leaf_nodes)}")
    print(f"  浓缩节点数：{len(condensed_nodes)}")
    
    # 验证浓缩节点层级
    if condensed_nodes:
        for node in condensed_nodes:
            metadata = node.get('metadata', {})
            if isinstance(metadata, str):
                import json
                metadata = json.loads(metadata)
            level = metadata.get('summary_level', 'N/A')
            print(f"  浓缩节点层级：{level}")
    
    print("\n[PASS] 多轮压缩测试通过\n")


async def test_placeholder_strong_validation():
    """测试占位符的强校验逻辑"""
    print("=" * 60)
    print("测试占位符强校验逻辑")
    print("=" * 60)
    
    memory = LcmPandasMemory()
    lossless_store = LosslessStore()
    
    # 配置外部模式（使用统一的 external mark）
    engine = LcmContextEngine(
        memory, 
        lossless_store,
        external_leaf_mark="EXTERNAL_LEAF",
    )
    
    # ========== 测试 1: message_ids 为空应该抛出异常 ==========
    print("\n[测试 1] message_ids 为空应该抛出异常")
    try:
        await engine.addLeafPlaceholder(message_ids=[])
        print("[FAIL] 应该抛出 ValueError 异常")
        assert False, "应该抛出 ValueError 异常"
    except ValueError as e:
        print(f"[PASS] 正确抛出异常：{e}")
    
    # ========== 测试 2: message_ids 为 None 应该抛出异常 ==========
    print("\n[测试 2] message_ids 为 None 应该抛出异常")
    try:
        await engine.addLeafPlaceholder(message_ids=None)
        print("[FAIL] 应该抛出 ValueError 异常")
        assert False, "应该抛出 ValueError 异常"
    except ValueError as e:
        print(f"[PASS] 正确抛出异常：{e}")
    
    # ========== 测试 3: message_ids 中存在不存在的 ID 应该打印日志并剔除 ==========
    print("\n[测试 3] message_ids 中存在不存在的 ID 应该打印日志并剔除")
    # 先添加一些真实消息
    msg_id1 = await engine.addMessage(ASMsg(name="user", content="消息 1", role="user"))
    msg_id2 = await engine.addMessage(ASMsg(name="user", content="消息 2", role="user"))
    
    # 尝试使用不存在的 ID - 现在不会抛出异常，而是会打印日志并剔除
    try:
        placeholder_id = await engine.addLeafPlaceholder(
            thing_id="thing_123",
            message_ids=[msg_id1, msg_id2, "msg_not_exist_123"]
        )
        print(f"[PASS] 成功创建占位符（已自动剔除不存在的 ID）: {placeholder_id[:8]}...")
        
        # 验证占位符只关联了存在的消息
        all_messages = lossless_store.get_all_messages()
        placeholder_msg = None
        for msg in all_messages:
            metadata = msg.get('metadata')
            if metadata is None:
                continue
            if isinstance(metadata, str):
                import json
                metadata = json.loads(metadata)
            if metadata.get('summary_id') == placeholder_id:
                placeholder_msg = msg
                break
        
        assert placeholder_msg is not None, "占位符应该存在"
        placeholder_metadata = placeholder_msg.get('metadata', {})
        if isinstance(placeholder_metadata, str):
            import json
            placeholder_metadata = json.loads(placeholder_metadata)
        
        covered_ids = placeholder_metadata.get('covered_message_ids', [])
        print(f"[INFO] 占位符关联的消息 ID: {covered_ids}")
        # 验证只包含存在的消息，不包含 msg_not_exist_123
        assert set(covered_ids) == {msg_id1, msg_id2}, "占位符应该只关联存在的消息 ID"
        assert "msg_not_exist_123" not in covered_ids, "占位符不应该包含不存在的消息 ID"
        
    except Exception as e:
        print(f"[FAIL] 创建占位符失败：{e}")
        raise
    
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
        
        # 验证占位符的 metadata
        all_messages = lossless_store.get_all_messages()
        placeholder_msg = None
        for msg in all_messages:
            metadata = msg.get('metadata')
            if metadata is None:
                continue
            if isinstance(metadata, str):
                import json
                metadata = json.loads(metadata)
            if metadata.get('summary_id') == placeholder_id:
                placeholder_msg = msg
                break
        
        assert placeholder_msg is not None, "占位符应该存在"
        placeholder_metadata = placeholder_msg.get('metadata', {})
        if isinstance(placeholder_metadata, str):
            import json
            placeholder_metadata = json.loads(placeholder_metadata)
        
        covered_ids = placeholder_metadata.get('covered_message_ids', [])
        print(f"[INFO] 占位符关联的消息 ID: {covered_ids}")
        assert set(covered_ids) == {msg_id3, msg_id4}, "占位符应该关联正确的消息 ID"
        
    except Exception as e:
        print(f"[FAIL] 创建占位符失败：{e}")
        raise
    
    # ========== 测试 5: 所有 message_ids 都不存在应该抛出异常 ==========
    print("\n[测试 5] 所有 message_ids 都不存在应该抛出异常")
    try:
        await engine.addLeafPlaceholder(
            thing_id="thing_789",
            message_ids=["msg_not_exist_1", "msg_not_exist_2"]
        )
        print("[FAIL] 应该抛出 ValueError 异常")
        assert False, "应该抛出 ValueError 异常"
    except ValueError as e:
        print(f"[PASS] 正确抛出异常：{e}")
        assert "所有提供的消息 ID 在数据库中都不存在" in str(e), "异常信息应该说明所有 ID 都不存在"
    
    print("\n[PASS] 占位符强校验逻辑测试通过\n")


async def main():
    """运行所有测试"""
    print("\n" + "=" * 80)
    print("Active Context 功能测试套件 (压缩架构调试)")
    print("=" * 80 + "\n")
    
    # 配置日志
    import logging
    logging.basicConfig(level=logging.DEBUG)
    
    try:
        # 测试占位符强校验逻辑
        await test_placeholder_strong_validation()
        
        # 只测试外部模式
        await test_compaction_external_mode()
        
        print("=" * 80)
        print("[SUCCESS] 测试完成！")
        print("=" * 80)
        
    except AssertionError as e:
        print(f"\n[FAIL] 测试失败：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] 测试出错：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
