#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LCM Context Engine 测试入口脚本

使用方法：
    # 在项目根目录运行
    python run_tests.py
    
    # 运行特定测试
    python run_tests.py test_context_leaf
    python run_tests.py test_context_core_integration
    
    # 运行所有测试
    python run_tests.py all
"""

import sys
import asyncio
from pathlib import Path

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))


async def run_test(test_name: str) -> bool:
    """运行单个测试脚本"""
    test_file = PROJECT_ROOT / "test" / f"{test_name}.py"
    
    if not test_file.exists():
        print(f"[ERROR] 测试文件不存在：{test_file}")
        return False
    
    print(f"\n{'='*100}")
    print(f"运行测试：{test_name}")
    print(f"{'='*100}\n")
    
    try:
        # 读取测试脚本内容
        test_code = open(test_file).read()
        
        # 执行测试脚本（但不执行 if __name__ == "__main__" 部分）
        # 而是直接调用 main 函数
        namespace = {'__file__': str(test_file)}
        exec(test_code, namespace)
        
        # 如果脚本中有 main 函数，调用它
        if 'main' in namespace:
            if asyncio.iscoroutinefunction(namespace['main']):
                await namespace['main']()
            else:
                namespace['main']()
        
        return True
    except Exception as e:
        print(f"\n[ERROR] {test_name} 运行失败：{e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """主函数"""
    # 默认运行的测试列表（快速测试，不包含 LLM 等慢速测试）
    default_tests = [
        "test_context_core_integration",
        "test_context_leaf",
        "test_context_compaction",
        "test_context_condensed_metadata",
        "test_context_active_context",
        "test_context_external_leaf",
    ]
    
    # 所有测试列表（包含 LLM 等慢速测试）
    all_tests = default_tests + [
        "test_context_summarizer",  # 包含 LLM 测试
    ]
    
    # 解析命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] == "all":
            # 运行所有测试（包含 LLM 等慢速测试）
            tests_to_run = all_tests
        elif sys.argv[1] == "fast":
            # 运行快速测试
            tests_to_run = default_tests
        elif sys.argv[1].startswith("--test="):
            # 运行指定的单个测试
            tests_to_run = [sys.argv[1].split("=", 1)[1]]
        else:
            # 运行指定的测试
            tests_to_run = sys.argv[1:]
    else:
        # 运行默认快速测试
        tests_to_run = default_tests
    
    print("="*100)
    print("LCM Context Engine 测试套件")
    print("="*100)
    print(f"\n运行测试：{', '.join(tests_to_run)}\n")
    print(f"提示：使用 'python run_tests.py all' 运行所有测试（包含 LLM），使用 'python run_tests.py fast' 运行快速测试\n")
    
    results = []
    
    for test_name in tests_to_run:
        result = await run_test(test_name)
        results.append((test_name, result))
    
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
    sys.exit(0 if success else 1)
