#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SPTA Agent Runtime Service - FastAPI Web SSE 服务入口

使用方法:
    python main.py
    
或带参数:
    python main.py --host 0.0.0.0 --port 8090
"""

import os
import sys
import asyncio
import logging
import argparse
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Any, List
from pathlib import Path

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from agentscope_runtime.engine import AgentApp
from agentscope_runtime.engine.schemas.agent_schemas import AgentRequest
from agentscope.message import Msg as ASMsg
from agentscope.memory import InMemoryMemory
from agentscope.tool import Toolkit, execute_python_code, execute_shell_command

from spta_agent import SPTAAgent, create_ollama_model, create_ollama_formatter
from spta_runner import SPTARunner

from ananxw_framework import AAXW_LOG_MGR
from ananxw_framework import AAXWLoggerJsonFormatFilter 

AAXW_MODULE_LOGGER:logging.Logger=AAXW_LOG_MGR.getModuleLogger(sys.modules[__name__],level=logging.WARNING)



sessions = {}

@asynccontextmanager
async def lifespan(app: AgentApp) -> AsyncGenerator[dict[str, Any], None]:
    """应用生命周期管理"""
    AAXW_MODULE_LOGGER.info("SPTA Agent Runtime Service 正在启动...")
    
    app_state = {}
    
    yield app_state
    
    AAXW_MODULE_LOGGER.info("SPTA Agent Runtime Service 正在关闭...")
    
    for session_id, agent in list(sessions.items()):
        try:
            await agent.stop_runtime()
            AAXW_MODULE_LOGGER.info(f"Session {session_id} 的 Agent 已停止")
        except Exception as e:
            AAXW_MODULE_LOGGER.error(f"停止 Agent 失败：{e}")

agent_app = AgentApp(
    app_name="SPTA Agent Runtime",
    app_description="SPTA (Sensing-Perceiving-Thinking-Acting) Agent 服务",
    lifespan=lifespan,
)

ui_lab_path = Path(__file__).parent / "lab_ui"
if ui_lab_path.exists():
    agent_app.mount("/ui", StaticFiles(directory=str(ui_lab_path), html=True), name="ui")
    AAXW_MODULE_LOGGER.info(f"已挂载 UI 静态文件：{ui_lab_path} (路径：/ui)")
else:
    AAXW_MODULE_LOGGER.warning(f"未找到 UI 构建目录：{ui_lab_path}")

async def create_agent_for_session(session_id: str, user_id: str) -> SPTAAgent:
    """为会话创建或获取 Agent"""
    if session_id not in sessions:
        AAXW_MODULE_LOGGER.info(f"创建新 Session: {session_id}")
        
        #TOOD 界面需要处理一下thinking消息。
        model = create_ollama_model("qwen3.5:cloud", stream=True, enable_thinking=False)
        # model = create_ollama_model("qwen3.5:9b", stream=True, enable_thinking=False)
        formatter = create_ollama_formatter()
        toolkit = Toolkit()
        toolkit.register_tool_function(execute_python_code)
        toolkit.register_tool_function(execute_shell_command)

        memory = InMemoryMemory()
        
        agent = SPTAAgent(
            name="SPTA-Assistant",
            model=model,
            memory=memory,
            toolkit=toolkit,
            formatter=formatter,
            sys_prompt="你是一个友好、有帮助的 AI 助手",
            life_goal="你是一个友好、有帮助的 AI 助手，基于 SPTA 架构",
            max_iters=10,
        )
        
        agent.set_msg_queue_enabled(True)
        AAXW_MODULE_LOGGER.info(f"已为 Agent 启用 msg_queue")
        
        await agent.start_runtime()
        await asyncio.sleep(0.5)
        
        sessions[session_id] = agent
        AAXW_MODULE_LOGGER.info(f"Session {session_id} 的 Agent 已启动")
    
    return sessions[session_id]

@agent_app.query(framework="agentscope")
async def query_func(
    self,
    msgs,
    request: AgentRequest = None,
    **kwargs,
):
    """处理用户查询 - 使用 SPTARunner 消费 msg_queue"""
    session_id = request.session_id
    user_id = request.user_id
    
    AAXW_MODULE_LOGGER.info(f"收到请求 - user_id: {user_id}, session_id: {session_id}")
    
    try:
        agent = await create_agent_for_session(session_id, user_id)
        
        if isinstance(msgs, str):
            user_msg = ASMsg(name="user", content=msgs, role="user")
        elif isinstance(msgs, list):
            user_msg = msgs[-1] if msgs else ASMsg(name="user", content="", role="user")
        else:
            user_msg = msgs
        
        AAXW_MODULE_LOGGER.info(f"发送消息到 Agent: {user_msg.content[:100] if user_msg.content else 'empty'}")
        
        # 使用 SPTARunner 处理请求
        runner = SPTARunner()
        runner.query_handler = agent
        runner.currentMsgs = msgs
        
        # 消费 msg_queue 获取消息（返回 Msg 对象）
        async for msg, last in runner.stream_query(request):
            AAXW_MODULE_LOGGER.info(f"SPTARunner 返回消息：last={last}, content={str(msg.content)[:100]}...")
            yield msg, last
                
    except asyncio.CancelledError:
        AAXW_MODULE_LOGGER.warning(f"Session {session_id} 请求被取消")
        raise
    
    except Exception as e:
        AAXW_MODULE_LOGGER.error(f"处理请求失败：{e}", exc_info=True)
        raise

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="SPTA Agent Runtime Service")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="服务主机地址")
    parser.add_argument("--port", type=int, default=8090, help="服务端口")
    parser.add_argument("--log-level", type=str, default="INFO", 
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"], 
                       help="日志级别")
    
    args = parser.parse_args()
    
    # logging.basicConfig(
    #     level=getattr(logging, args.log_level),
    #     format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    # )
    
    # AAXW_MODULE_LOGGER.setLevel(getattr(logging, args.log_level))
    
    AAXW_MODULE_LOGGER.info(f"启动服务：http://{args.host}:{args.port}")
    AAXW_MODULE_LOGGER.info(f"API 端点：http://{args.host}:{args.port}/process")
    AAXW_MODULE_LOGGER.info(f"健康检查：http://{args.host}:{args.port}/health")
    AAXW_MODULE_LOGGER.info(f"Web 界面：http://{args.host}:{args.port}/ui")
    
    agent_app.run(host=args.host, port=args.port, web_ui=False)

if __name__ == "__main__":
    main()
