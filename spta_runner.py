# -*- coding: utf-8 -*-
"""
SPTA Runner - 处理 SPTA Agent 的 msg_queue 消费

参考 CoPaw 的 stream_printing_messages 实现，
使用共享队列和 task done_callback 来检测结束。
"""

import asyncio
import logging
from typing import Any, AsyncIterator, Optional

from agentscope.message import Msg as ASMsg
from agentscope.message import Msg
from agentscope_runtime.engine.runner import Runner
from agentscope.pipeline import stream_printing_messages
import sys

from ananxw_framework import AAXW_LOG_MGR
from ananxw_framework import AAXWLoggerJsonFormatFilter 

from spta_agent import SPTAAgent

AAXW_MODULE_LOGGER:logging.Logger=AAXW_LOG_MGR.getModuleLogger(sys.modules[__name__],level=logging.WARNING)


class SPTARunner(Runner):
    """SPTA 专用 Runner，使用 stream_printing_messages 对接 SSE
    
    特点：
    - 使用共享的 msg_queue
    - 通过 task done_callback 检测完成
    - 与 CoPaw 实现方式一致
    """
    
    def __init__(self):
        super().__init__()
        self.framework_type = "agentscope"
        self.currentMsgs = None
    
    async def stream_query(self, request: Any, *args: Any, **kwargs: Any) -> AsyncIterator[tuple[Msg, bool]]:
        """流式查询，使用 stream_printing_messages
        
        Args:
            request: AgentRequest 或其他请求对象
            *args: 其他参数
            **kwargs: 其他关键字参数
            
        Yields:
            tuple[Msg, bool]: (消息对象，是否最后一条)
        """
        AAXW_MODULE_LOGGER.info("SPTARunner.stream_query 开始")
        
        try:
            agent = self.query_handler
            AAXW_MODULE_LOGGER.info(f"query_handler: {agent}")
            
            if not isinstance(agent, SPTAAgent):
                AAXW_MODULE_LOGGER.error(f"query_handler 不是 SPTAAgent 实例: {type(agent)}")
                yield (Msg(name="system", content="Agent 类型错误", role="system"), True)
                return
            
            # 使用从 main.py 传入的 msgs
            msgs = self.currentMsgs if self.currentMsgs else []
            
            # 提取用户消息用于日志
            user_msg = self.extract_user_message(msgs)
            AAXW_MODULE_LOGGER.info(f"用户消息：{user_msg.content[:100] if user_msg.content else 'empty'}...")
            
            # 构建消息列表
            if isinstance(msgs, list):
                msg_list = msgs
            else:
                msg_list = [msgs] if msgs else []
            
            # 使用 stream_printing_messages - 与 CoPaw 实现一致
            async for msg, last in stream_printing_messages(
                agents=[agent],
                coroutine_task=agent(msg_list),
            ):
                AAXW_MODULE_LOGGER.debug(f"stream_printing_messages 返回: last={last}, content={str(msg.content)[:100]}...")
                yield msg, last
            
            AAXW_MODULE_LOGGER.info("stream_printing_messages 结束")
                
        except Exception as e:
            AAXW_MODULE_LOGGER.error(f"SPTARunner.stream_query 错误：{e}", exc_info=True)
            yield (Msg(name="system", content=f"错误：{str(e)}", role="system"), True)
    
    def extract_user_message(self, request: Any) -> ASMsg:
        """从请求中提取用户消息"""
        if isinstance(request, str):
            return ASMsg(name="user", content=request, role="user")
        elif hasattr(request, 'messages') and request.messages:
            last_msg = request.messages[-1] if request.messages else None
            if isinstance(last_msg, dict):
                return ASMsg(
                    name=last_msg.get('name', 'user'),
                    content=last_msg.get('content', ''),
                    role=last_msg.get('role', 'user')
                )
            elif isinstance(last_msg, ASMsg):
                return last_msg
        return ASMsg(name="user", content="", role="user")
