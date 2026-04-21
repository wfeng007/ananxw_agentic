#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
摘要器测试

测试内容：
1. SimpleSummarizer - 简单拼接摘要（快速）
2. LLMSummarizer - LLM 生成摘要（需要 Ollama，慢速）
3. 对比测试 - Simple vs LLM 摘要质量对比（慢速）
4. 外部模式下的占位符摘要生成（快速）

运行方式：
- 默认运行：只运行快速测试（SimpleSummarizer + 外部模式）
- 运行所有测试：python test_context_summarizer.py --all
"""

import asyncio
import sqlite3
import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from agentscope.message import Msg as ASMsg
from context_engine import LcmContextEngine
from context_model_store import DEFAULT_DB_PATH
from agentscope.model import OllamaChatModel


# 全局标志：是否运行 LLM 测试
RUN_LLM_TESTS = False


def clear_database():
    """清理数据库"""
    conn = sqlite3.connect(DEFAULT_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM messages")
    conn.commit()
    conn.close()
    print("  [OK] 数据库已清空")


# ============================================================================
# 测试 1: SimpleSummarizer
# ============================================================================

async def test_simple_summarizer():
    """测试 SimpleSummarizer（简单拼接）"""
    print("\n" + "="*80)
    print("测试 1: SimpleSummarizer - 简单拼接摘要")
    print("="*80)
    
    clear_database()
    
    # 创建引擎（外部模式，以允许手动创建 Leaf）
    print("\n创建 LcmContextEngine (SimpleSummarizer，外部模式)...")
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark="EXTERNAL_LEAF",
    )
    
    # 创建测试消息
    messages = [
        ASMsg(name="user", content="你好，我想学习 Python 编程，应该从哪里开始？", role="user"),
        ASMsg(name="assistant", content="学习 Python 可以从基础语法开始。建议先学习变量、数据类型、控制流程（if/else、循环）、函数等基础知识。", role="assistant"),
        ASMsg(name="user", content="有什么好的学习资源推荐吗？", role="user"),
        ASMsg(name="assistant", content="推荐资源：1) 官方文档 (python.org) 2) Codecademy 的 Python 课程 3)《Python Crash Course》书籍。", role="assistant"),
    ]
    
    print(f"\n添加 {len(messages)} 条测试消息...")
    msg_ids = []
    for msg in messages:
        msg_id = await engine.addMessage(msg)
        msg_ids.append(msg_id)
    
    # 创建叶子节点占位符
    print("创建叶子节点占位符...")
    leaf_id = await engine.addLeafPlaceholder(
        thing_id="thing_python_intro",
        message_ids=msg_ids,
    )
    
    # 生成摘要
    print("生成摘要...")
    summary = await engine.generateLeafSummary(
        summary_id=leaf_id,
        message_ids=msg_ids,
    )
    
    print(f"\n叶子节点 ID: {leaf_id[:12]}...")
    print(f"生成的摘要:\n{'-'*60}")
    print(summary)
    print(f"{'-'*60}")
    
    # 验证
    assert len(summary) > 0, "摘要不应为空"
    print("\n[OK] SimpleSummarizer 测试通过")
    
    return engine


# ============================================================================
# 测试 2: LLMSummarizer
# ============================================================================

async def test_llm_summarizer():
    """测试 LLMSummarizer（需要 Ollama qwen3.5:9b）"""
    print("\n" + "="*80)
    print("测试 2: LLMSummarizer - LLM 生成摘要")
    print("="*80)
    
    clear_database()
    
    # 创建 LLM 模型
    print("\n初始化 Ollama 模型 (qwen3.5:9b)...")
    try:
        model = OllamaChatModel(
            model_name="qwen3.5:9b",
            stream=False,
        )
        print("  [OK] 模型初始化成功")
    except Exception as e:
        print(f"  [SKIP] 无法连接 Ollama: {e}")
        return None
    
    # 创建引擎（使用 LLM 摘要器，外部模式）
    print("创建 LcmContextEngine (LLMSummarizer，外部模式)...")
    engine = LcmContextEngine(
        model=model,
        cleanup_strategy="manual",
        external_leaf_mark="EXTERNAL_LEAF",
    )
    
    # 创建测试消息
    messages = [
        ASMsg(name="user", content="今天天气真好，阳光明媚，适合户外活动。", role="user"),
        ASMsg(name="assistant", content="是的，这样的好天气不应该浪费。可以考虑去公园散步、骑自行车或者野餐。", role="assistant"),
        ASMsg(name="user", content="我打算去爬山，有什么建议吗？", role="user"),
        ASMsg(name="assistant", content="爬山是个好选择！建议：1) 穿舒适的运动鞋 2) 带足够的水 3) 注意防晒 4) 提前查看天气预报。", role="assistant"),
    ]
    
    print(f"\n添加 {len(messages)} 条测试消息...")
    msg_ids = []
    for msg in messages:
        msg_id = await engine.addMessage(msg)
        msg_ids.append(msg_id)
    
    # 创建叶子节点占位符
    print("创建叶子节点占位符...")
    leaf_id = await engine.addLeafPlaceholder(
        thing_id="thing_outdoor_activity",
        message_ids=msg_ids,
    )
    
    # 使用 LLM 生成摘要
    print("调用 LLM 生成摘要 (这可能需要几秒到几十秒)...")
    try:
        summary = await engine.generateLeafSummary(
            summary_id=leaf_id,
            message_ids=msg_ids,
        )
        
        print(f"\n[OK] LLM 摘要生成成功!")
        print(f"\n生成的摘要:\n{'-'*60}")
        print(summary)
        print(f"{'-'*60}")
        
        # 验证
        assert len(summary) > 0, "摘要不应为空"
        assert len(summary) > 20, "摘要应该有一定长度"
        
        print("\n[OK] LLMSummarizer 测试通过")
        return engine
        
    except Exception as e:
        print(f"\n[Failed] LLM 摘要生成失败：{e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# 测试 3: 对比测试 - Simple vs LLM
# ============================================================================

async def test_summarizer_comparison():
    """对比 SimpleSummarizer 和 LLMSummarizer 的摘要质量"""
    print("\n" + "="*80)
    print("测试 3: 摘要器对比 - SimpleSummarizer vs LLMSummarizer")
    print("="*80)
    
    clear_database()
    
    # 测试消息（更丰富的对话）
    test_messages = [
        ASMsg(name="user", content="你好，我最近想学习编程，但不知道从哪里开始。", role="user"),
        ASMsg(name="assistant", content="你好！学习编程是个很好的决定。建议你先明确学习目标，比如是想做网站开发、数据分析还是人工智能？不同的方向有不同的入门语言。", role="assistant"),
        ASMsg(name="user", content="我对人工智能比较感兴趣。", role="user"),
        ASMsg(name="assistant", content="人工智能方向很好！建议从 Python 开始，它是 AI 领域的主流语言。学习路线：1) Python 基础语法 2) 数学基础（线性代数、概率论）3) 机器学习库（scikit-learn）4) 深度学习框架（TensorFlow 或 PyTorch）。", role="assistant"),
        ASMsg(name="user", content="数学基础需要多深？我有点担心。", role="user"),
        ASMsg(name="assistant", content="入门阶段不需要太深。理解基本概念即可：向量、矩阵运算、概率分布等。可以在学习过程中逐步深化，不必一开始就精通。实践项目更重要！", role="assistant"),
    ]
    
    # ========== 测试简单摘要器 ==========
    print("\n" + "-"*80)
    print("1. SimpleSummarizer (简单拼接)")
    print("-"*80)
    
    engine_simple = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark="EXTERNAL_LEAF",
    )
    
    print(f"\n添加 {len(test_messages)} 条测试消息...")
    msg_ids = []
    for msg in test_messages:
        msg_id = await engine_simple.addMessage(msg)
        msg_ids.append(msg_id)
    
    leaf_id_simple = await engine_simple.addLeafPlaceholder(
        message_ids=msg_ids,
    )
    
    print("生成摘要...")
    summary_simple = await engine_simple.generateLeafSummary(
        summary_id=leaf_id_simple,
        message_ids=msg_ids,
    )
    
    print(f"\n摘要内容:\n{summary_simple}")
    print(f"\n字符数：{len(summary_simple)}")
    print(f"特点：机械拼接，保留原文，信息完整但缺乏组织")
    
    # ========== 测试 LLM 摘要器 ==========
    print("\n" + "-"*80)
    print("2. LLMSummarizer (LLM 智能摘要)")
    print("-"*80)
    
    clear_database()
    
    print("初始化 Ollama (qwen3.5:9b)...", end=" ", flush=True)
    try:
        model = OllamaChatModel(
            model_name="qwen3.5:9b",
            stream=False,
        )
        print("[OK]")
    except Exception as e:
        print(f"[Failed] {e}")
        return False
    
    engine_llm = LcmContextEngine(
        model=model,
        cleanup_strategy="manual",
        external_leaf_mark="EXTERNAL_LEAF",
    )
    
    print(f"\n添加 {len(test_messages)} 条测试消息...")
    msg_ids = []
    for msg in test_messages:
        msg_id = await engine_llm.addMessage(msg)
        msg_ids.append(msg_id)
    
    leaf_id_llm = await engine_llm.addLeafPlaceholder(
        message_ids=msg_ids,
    )
    
    print("调用 LLM 生成摘要...", end=" ", flush=True)
    try:
        summary_llm = await engine_llm.generateLeafSummary(
            summary_id=leaf_id_llm,
            message_ids=msg_ids,
        )
        print("[OK]")
        
        print(f"\n摘要内容:\n{summary_llm}")
        print(f"\n字符数：{len(summary_llm)}")
        print(f"特点：语义理解，逻辑连贯，重点突出")
    except Exception as e:
        print(f"[Failed] {e}")
        return False
    
    # ========== 对比分析 ==========
    print("\n" + "="*80)
    print("对比分析")
    print("="*80)
    
    print(f"\n长度对比:")
    print(f"  - SimpleSummarizer: {len(summary_simple)} 字符")
    print(f"  - LLMSummarizer:    {len(summary_llm)} 字符")
    
    print(f"\n质量对比:")
    print(f"  SimpleSummarizer:")
    print(f"    [+] 快速、确定性高")
    print(f"    [+] 保留原文信息")
    print(f"    [-] 缺乏语义理解")
    print(f"    [-] 可能包含冗余信息")
    
    print(f"\n  LLMSummarizer:")
    print(f"    [+] 语义理解，逻辑连贯")
    print(f"    [+] 提炼关键信息")
    print(f"    [+] 可读性好")
    print(f"    [-] 需要 LLM 资源")
    print(f"    [-] 速度较慢")
    
    print(f"\n适用场景:")
    print(f"  - SimpleSummarizer: 快速原型、资源受限、对摘要质量要求不高")
    print(f"  - LLMSummarizer:    生产环境、用户体验重要、需要高质量摘要")
    
    print("\n[OK] 对比测试完成")
    return True


# ============================================================================
# 测试 3: 外部模式占位符摘要
# ============================================================================

async def test_external_mode_summary():
    """测试外部模式下的占位符摘要生成"""
    print("\n" + "="*80)
    print("测试 3: 外部模式 - 占位符摘要生成")
    print("="*80)
    
    clear_database()
    
    # 创建引擎（外部模式）
    print("\n创建 LcmContextEngine (外部模式)...")
    engine = LcmContextEngine(
        cleanup_strategy="manual",
        external_leaf_mark="EXTERNAL_LEAF",
    )
    
    # 创建测试消息
    messages = [
        ASMsg(name="user", content="Python 是什么编程语言？", role="user"),
        ASMsg(name="assistant", content="Python 是一种高级编程语言，由 Guido van Rossum 于 1989 年发明。它以简洁易读的语法著称。", role="assistant"),
        ASMsg(name="user", content="Python 适合做什么？", role="user"),
        ASMsg(name="assistant", content="Python 广泛应用于 Web 开发、数据分析、人工智能、自动化脚本等领域。", role="assistant"),
    ]
    
    print(f"\n添加 {len(messages)} 条测试消息...")
    msg_ids = []
    for msg in messages:
        msg_id = await engine.addMessage(msg)
        msg_ids.append(msg_id)
    
    # 创建外部 Leaf 占位符
    print("创建外部 Leaf 占位符...")
    leaf_id = await engine.addLeafPlaceholder(
        thing_id="thing_python_intro_external",
        message_ids=msg_ids,
    )
    
    # 使用 generateLeafSummary 生成摘要
    print("调用 generateLeafSummary 生成摘要...")
    summary = await engine.generateLeafSummary(
        summary_id=leaf_id,
        message_ids=msg_ids,
    )
    
    print(f"\n叶子节点 ID: {leaf_id[:12]}...")
    print(f"生成的摘要:\n{'-'*60}")
    print(summary)
    print(f"{'-'*60}")
    
    # 验证
    assert len(summary) > 0, "摘要不应为空"
    print("\n[OK] 外部模式占位符摘要测试通过")
    
    return engine


# ============================================================================
# 主函数
# ============================================================================

async def main():
    """运行所有测试"""
    global RUN_LLM_TESTS
    
    # 解析命令行参数
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        RUN_LLM_TESTS = True
    
    print("\n" + "="*80)
    print("摘要器测试套件")
    print("="*80)
    print("\n测试内容:")
    print("  1. SimpleSummarizer - 简单拼接摘要（快速）")
    if RUN_LLM_TESTS:
        print("  2. LLMSummarizer - LLM 生成摘要（需要 Ollama）")
        print("  3. 对比测试 - Simple vs LLM 摘要质量对比")
    print("  4. 外部模式 - 占位符摘要生成（快速）")
    print("="*80)
    print(f"\n运行模式：{'所有测试（包含 LLM）' if RUN_LLM_TESTS else '快速测试（跳过 LLM）'}")
    if not RUN_LLM_TESTS:
        print(f"提示：使用 'python test_context_summarizer.py --all' 运行所有测试\n")
    
    results = []
    
    # 测试 1: SimpleSummarizer（快速）
    try:
        await test_simple_summarizer()
        results.append(("SimpleSummarizer", True))
    except Exception as e:
        print(f"\n[ERROR] SimpleSummarizer 测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("SimpleSummarizer", False))
    
    # 测试 2: LLMSummarizer（慢速，可选）
    if RUN_LLM_TESTS:
        try:
            engine = await test_llm_summarizer()
            results.append(("LLMSummarizer", engine is not None))
        except Exception as e:
            print(f"\n[ERROR] LLMSummarizer 测试失败：{e}")
            import traceback
            traceback.print_exc()
            results.append(("LLMSummarizer", False))
        
        # 测试 3: 对比测试（慢速，可选）
        try:
            result = await test_summarizer_comparison()
            results.append(("对比测试", result))
        except Exception as e:
            print(f"\n[ERROR] 对比测试失败：{e}")
            import traceback
            traceback.print_exc()
            results.append(("对比测试", False))
    
    # 测试 4: 外部模式（快速）
    try:
        await test_external_mode_summary()
        results.append(("外部模式", True))
    except Exception as e:
        print(f"\n[ERROR] 外部模式测试失败：{e}")
        import traceback
        traceback.print_exc()
        results.append(("外部模式", False))
    
    # 总结
    print("\n" + "="*80)
    print("测试总结")
    print("="*80)
    
    passed_count = sum(1 for _, result in results if result)
    total_count = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status}: {test_name}")
    
    print(f"\n总计：{passed_count}/{total_count} 通过")
    print("="*80)
    
    return passed_count == total_count


if __name__ == "__main__":
    success = asyncio.run(main())
    exit(0 if success else 1)
