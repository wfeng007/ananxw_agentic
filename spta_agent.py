#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于 AgentScope AgentBase 的 SPTA Agent 实现

特点：
- 直接继承 AgentBase
- 使用 AgentScope 的 Model、Memory、Toolkit 组件
- 实现 SPTA (Sensing-Perceiving-Thinking-Acting) 状态机
- 自治运行时：事件队列 + 自动触发
- 反射模式：AUTOMATIC / DIRECTNESS / PERCEPTION
"""

import sys
import asyncio
import logging
from typing import Any, Optional, Callable, final
from enum import Enum
from dataclasses import dataclass, field
import traceback
import json
from typing import Type
from pydantic import BaseModel
from typing import Final
import uuid



from ananxw_framework import AAXW_LOG_MGR
from ananxw_framework import AAXWLoggerJsonFormatFilter 

from agentscope.message import Msg as ASMsg
from agentscope.agent import AgentBase
from agentscope.memory import InMemoryMemory
from agentscope.tool import Toolkit
from agentscope.model import OllamaChatModel
from agentscope.formatter import OllamaChatFormatter
from agentscope.memory import MemoryBase
from agentscope.formatter import FormatterBase
from agentscope.model import ChatModelBase

# Plan 相关导入
from agentscope.plan import PlanNotebook, SubTask

from agentscope.tool import Toolkit, execute_python_code, execute_shell_command  # 导入工具集



AAXW_MODULE_LOGGER:logging.Logger=AAXW_LOG_MGR.getModuleLogger(sys.modules[__name__])


class SensoryReflexMode(str, Enum):
    """反射模式"""
    AUTOMATIC = "automatic"
    DIRECTNESS = "directness"
    PERCEPTION = "perception"


# 可以考虑用 pydantic 的 baseModel。
@dataclass
class AgentSPTAState:
    """SPTA 状态常量，状态机上下文，在各状态之间传递重要信息"""

    SENSING = "SENSING"
    PERCEIVING = "PERCEIVING"
    THINKING = "THINKING"
    ACTING = "ACTING"
    END = "END"


    
    agent: Optional[Any] = field(default=None)

    # 当前状态，流转时使用
    current_state: str = field(default=SENSING)
    
    # context
    # event==thing
    current_event: Any = field(default=None)
    current_message: ASMsg|str = field(default=None)  # 可以是 str 或 ASMsg 对象
    #扩展状态记忆，用于state级别存储临时状态信息
    state_memory: dict = field(default_factory=dict) # {}

    # current_action_name: str = field(default="") #未使用
    # next_action_name: str = field(default="") #未使用
    # perceiving_output: Any = field(default=None) # 未使用


    def reset_per_tick(self) -> None: 
        """每轮重置临时状态，保留持久状态"""
        self.current_state = self.SENSING
        self.current_event = None
        self.current_message = None
        self.state_memory = {}

    def get_thing(self) -> Optional["AgentThing"]:
        """获取当前关联的 AgentThing（如果存在）"""
        if isinstance(self, AgentThing):
            return self
        if isinstance(self.current_event, AgentThing):
            return self.current_event
        return None

    def transition_to(self, new_state: str) -> "AgentSPTAState":
        """快速转换状态并返回自身"""
        self.current_state = new_state
        return self


# ========== 自定义 Future 抽象基类 ==========

from abc import ABC, abstractmethod

class SimpleFuture(ABC):
    """
    简单的 Future 抽象基类（类似 Java CompletableFuture）
    
    提供必要接口：
    1. done() - 检查是否完成
    2. result_async(timeout) - 异步等待并获取结果
    3. set_result(result) - 设置结果
    4. set_exception(exception) - 设置异常
    """
    
    @abstractmethod
    def is_done(self) -> bool:
        """检查是否完成"""
        pass
    
    @abstractmethod
    async def result_async(self, timeout: Optional[float] = None) -> Any:
        """异步等待并获取结果"""
        pass
    
    @abstractmethod
    def set_result(self, result: Any):
        """设置结果（内部使用）"""
        pass
    
    @abstractmethod
    def set_exception(self, exception: Exception):
        """设置异常（内部使用）"""
        pass


# ========== AgentThing 类 ==========

class ThingType(str, Enum):
    """Thing 类型枚举"""
    INNER = "INNER"      # 内部事件
    ENV = "ENV"          # 环境事件
    MESSAGE = "MESSAGE"  # 消息事件


@dataclass
class AgentThing(AgentSPTAState, SimpleFuture):
    """
    SPTA Thing - 感知事件与 Future 包装器
    
    继承自 AgentSPTAState 和 SimpleFuture，提供：
    1. AgentSPTAState 的所有状态管理能力
    2. Future 异步等待功能
    3. should_rerun() 判断是否需要重入
    """
    # 事件基本信息（扩展 AgentSPTAState）
    thing_id: str = field(default_factory=lambda: str(uuid.uuid4()))  # 事件唯一标识
    thing_parent_id: str = field(default=None)  # 父事件唯一标识
    reception_message: ASMsg|str = field(default=None)    # 入口消息，首次进入的外部构造出的消息
    rerun_todo_message: ASMsg|str =  field(default=None)  #指向下次要处理的消息，用于重入
    result_message: ASMsg|str = field(default=None)       # 结果消息，thing完成后的结果
    thing_type: ThingType = field(default=ThingType.MESSAGE)  # 事件类型
    thing_source: str = field(default="user")                       # 事件来源
    rerun_count: int = field(default=0)                            # 重入次数
    # agent
    session_id: str = field(default=None)  # 所会话ID
    
    MAX_RERUN_COUNT: Final[int] = 20  # 最大重入次数

    # Future 实现相关字段
    _done: bool = field(default=False, init=False, repr=False)
    _exception: Optional[Exception] = field(default=None, init=False, repr=False)
    
    # 实现 SimpleFuture 接口
    def is_done(self) -> bool:
        """检查是否完成"""
        return self._done
    
    def mark_done(self,dongflag:bool=True) -> bool:
        """标记为完成"""
        self._done=dongflag
        return self._done
    
    async def result_async(self, timeout: Optional[float] = None) -> Any:
        """
        异步等待并获取结果
        
        Args:
            timeout: 超时时间（秒），None 表示无限等待
            
        Returns:
            结果（Msg、str 或 None）
            
        Raises:
            asyncio.TimeoutError: 超时
            Exception: 执行异常
        """
        start_time = asyncio.get_event_loop().time()
        
        while not self.is_done():
            if timeout is not None:
                elapsed = asyncio.get_event_loop().time() - start_time
                if elapsed >= timeout:
                    raise asyncio.TimeoutError(f"等待 Future 结果超时（{timeout}秒）")
                remaining = timeout - elapsed
                await asyncio.sleep(min(0.3, remaining))
            else:
                await asyncio.sleep(0.3)
        
        if self._exception:
            raise self._exception
        
        return self.result_message
    
    def attach_state(self, state: AgentSPTAState|None)->AgentSPTAState:
        """将状态绑定到事件,如果状态为空,则使用自己或创建一个新的状态"""
        if state is None:
            if isinstance(self, AgentSPTAState):
                self.current_event = self
                return self
            else:
                state = AgentSPTAState()
                state.current_event = self
                return state
        else:
            state.current_event = self
            return state


    def check_type(self, expected_type: ThingType) -> bool:
        """检查事件类型是否为 INNER"""
        return self.thing_type == expected_type
    
    def set_result(self, result: ASMsg|str):
        """设置结果（内部使用）"""
        self.result_message = result
    # 可以finally兜底用
    def set_result_check_done(self, result: ASMsg|str):
        """设置结果并设置为已完成
            如果已经完成且有内容,则返回 False
            如果设置成功,则设置结果并返回 True
        """
        if self._done and self.result_message is not None:
            # 已完成且有内容,则返回 False
            return False
        self.result_message = result
        self._done = True
        return True
    
    def set_exception(self, exception: Exception):
        """设置异常（内部使用）"""
        self._exception = exception

    def is_ready_rerun(self) -> bool:
        """判断当前是否已经待 rerun 状态（rerun_todo_message 不为空）"""
        return self.rerun_todo_message is not None and self.thing_type==ThingType.INNER

    def clear_rerun(self) -> None:
        """清空 rerun 消息（单对象队列）"""
        self.rerun_todo_message = None

    def push_rerun_message(self, message: ASMsg|str) -> None:
        """push 一个 rerun 消息（单对象队列，新值会覆盖旧值）"""
        self.rerun_todo_message = message
    
    def get_max_rerun_count(self) -> int:
        """获取最大重入次数"""
        return self.MAX_RERUN_COUNT

    def pop_rerun_message(self) -> ASMsg|str|None:
        """pop 并返回 rerun 消息，同时内部清空（相当于自动变成非 rerun 状态）"""
        if self is None:
            return None
        msg = self.rerun_todo_message
        self.rerun_todo_message = None
        return msg
    
    def increment_rerun_count(self) -> int:
        """增加重入次数"""
        self.rerun_count += 1
        return self.rerun_count

    def is_beyond_max_rerun_count(self) -> bool:
        """判断是否超过最大重入次数"""
        return self.rerun_count >= self.get_max_rerun_count()

    def ready_to_rerun_and_check_count(self, message: ASMsg|str) -> bool:
        """检查是否超过最大重入次数并重入"""
        if self.is_beyond_max_rerun_count():
            return False
        # 设置为 ready_to_rerun 状态
        self.push_rerun_message(message)
        self.thing_type = ThingType.INNER
        return True
    
    def __str__(self) -> str:
        """字符串表示"""
        status = "completed" if self._done else "pending"
        return f"AgentThing(type={self.thing_type.value}, source={self.thing_source}, status={status})"


def create_ollama_model(model_name: str = "qwen3.5:cloud", **kwargs):
    """创建 Ollama 本地模型实例"""
    return OllamaChatModel(model_name=model_name, **kwargs)


def create_ollama_formatter():
    """创建 Ollama 格式化器"""
    return OllamaChatFormatter()


@AAXW_LOG_MGR.classLogger(level=logging.DEBUG)
class SPTAAgent(AgentBase):
    """
    SPTA Agent - 基于 AgentScope AgentBase 的实现

    特点:
    - 直接继承 AgentBase
    - 组件化：Model、Memory、Toolkit 可插拔
    - 事件驱动：stemQueue 接收事件
    - 反射模式：AUTOMATIC / DIRECTNESS / PERCEPTION
    - 自治运行：runtime 循环自动处理事件
    """
    AAXW_CLASS_LOGGER: logging.Logger

    supported_hook_types = [
        "pre_reply",
        "post_reply",
        "pre_print",
        "post_print",
        "pre_observe",
        "post_observe",
    ]

    def __init__(
        self,
        name: str,
        model: ChatModelBase,
        formatter: FormatterBase,
        sys_prompt: str = "",
        memory: MemoryBase | None = None,
        toolkit: Toolkit | None = None,
        life_goal: str = "",
        max_iters: int = 10,
        plan_notebook: PlanNotebook | None = None,
    ):
        super().__init__()
        self.name = name

        self._sys_prompt = sys_prompt
        self.life_goal = life_goal
        self.max_iters = max_iters

        self.model = model
        self.memory = memory
        self.toolkit = toolkit or Toolkit()
        self.formatter = formatter

        self.stemQueue: asyncio.Queue[AgentThing] = asyncio.Queue()
        self._running = False
        self._runtime_task: Optional[asyncio.Task] = None

        # Plan 功能支持
        self.plan_notebook = plan_notebook
        if self.plan_notebook:
            for tool in self.plan_notebook.list_tools():
                self.toolkit.register_tool_function(tool)
            self.AAXW_CLASS_LOGGER.info(f"Plan 功能已启用")

        # agent 本身的强制控制。其实之后可能不能直接设置。
        self._current_reflex_mode = SensoryReflexMode.AUTOMATIC

        self.register_state("name")
        self.register_state("_sys_prompt")

        self.AAXW_CLASS_LOGGER.info(f"SPTAgent {self.name} initialized")

    @property
    def sys_prompt(self) -> str:
        ## 这里有问题，系统提示词应该固定。提供角色，不应该包含工具技能吧。
        # agent_skill_prompt = self.toolkit.get_agent_skill_prompt()
        # if agent_skill_prompt:
        #     return self._sys_prompt + "\n\n" + agent_skill_prompt
        if self.life_goal:
            return self._sys_prompt  + "\n\n [长期目标]：" + self.life_goal+"\n"
        return self._sys_prompt

    #原始实现要求就是等待。
    async def reply(self, msg: ASMsg | list[ASMsg] | None = None) -> ASMsg:
        """SPTA 主回复逻辑 - 使用 Future 模式等待执行完成"""
        self.AAXW_CLASS_LOGGER.info(f"SPTAgent.reply 被调用，msg={msg}")
        
        if not msg:
            return ASMsg(name=self.name, content="无输入消息", role="assistant")
        
        # 处理 list 类型的 msg
        if isinstance(msg, list):
            if len(msg) > 0:
                # 取最后一条消息
                msg = msg[-1]
            else:
                return ASMsg(name=self.name, content="无输入消息", role="assistant")
        
        # 提取消息内容
        message_content = ""
        if hasattr(msg, 'content'):
            if isinstance(msg.content, str):
                message_content = msg.content
            else:
                message_content = str(msg.content)
        
        # 创建 AgentThing 并放入队列
        thing = self.sense_message(
            message=message_content,
            source=msg.name if hasattr(msg, 'name') else "user",
        )
        
        # TODO 放到外面配置去
        timeout_sec=600.0 # 300 秒超时
        # 等待 Thing 执行完成（Future 模式）
        try:
            result = await thing.result_async(timeout=timeout_sec)  
            self.AAXW_CLASS_LOGGER.info(f"AgentThing 执行完成，结果：{result}")
            
            # 如果有 result_message，直接返回
            if result:
                if isinstance(result, ASMsg):
                    return result
                else:
                    return ASMsg(name=self.name, content=str(result), role="assistant")
        except asyncio.TimeoutError as e:
            self.AAXW_CLASS_LOGGER.error(f"等待 AgentThing 结果超时：{e}")
            # 返回超时消息并打印到 msg_queue，让界面可以看到
            timeout_msg = ASMsg(
                name=self.name,
                content=f"⏱️ 处理超时（{timeout_sec}秒），请稍后重试或尝试更简单的问题",
                role="assistant"
            )
            await self.print(timeout_msg, last=True)
            return timeout_msg
        
        # 默认返回
        return ASMsg(name=self.name, content="处理完成", role="assistant")
    
    async def print(self, msg: ASMsg, last: bool = True, speech: str | None = None) -> None:
        """扩展 print() 方法，添加 SPTA 特定的处理逻辑
        
        Args:
            msg: 要打印的消息
            last: 是否是最后一条消息
            speech: 语音内容（可选）
        """
        # SPTA 特定的消息处理逻辑
        # 1. 过滤或转换消息内容（如需要）
        # 2. 添加 SPTA 状态标记
        # 3. 日志记录
        
        if isinstance(msg.content, list):
            # 处理列表格式的内容
            text_parts = []
            for block in msg.content:
                if isinstance(block, dict) and block.get('type') == 'text':
                    text_parts.append(block.get('text', ''))
            if text_parts:
                # self.AAXW_CLASS_LOGGER.debug(
                #     f"[{self.name}] print() - {'[LAST] ' if last else ''}{''.join(text_parts)[:200]}..."
                # )
                pass
        elif isinstance(msg.content, str):
            # self.AAXW_CLASS_LOGGER.debug(
            #     f"[{self.name}] print() - {'[LAST] ' if last else ''}{msg.content[:200]}..."
            # )
            pass
        
        # 调用基类的 print() 放入 msg_queue
        # Windows 控制台编码问题处理：在调用基类前确保内容可以安全输出
        try:
            await super().print(msg, last=last, speech=speech)
        except UnicodeEncodeError as e:
            # 如果发生编码错误，尝试清理内容后再次打印
            self.AAXW_CLASS_LOGGER.error(f"打印时遇到编码问题：{e}")
            # 清理无法编码的字符
            if isinstance(msg.content, str):
                msg.content = msg.content.encode('gbk', 'ignore').decode('gbk')
            elif isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, dict) and block.get('type') == 'text':
                        text = block.get('text', '')
                        block['text'] = text.encode('gbk', 'ignore').decode('gbk')
            await super().print(msg, last=last, speech=speech)
    
    async def _run(self) -> None:
        """运行 SPTA 状态机 - 自治运行时主循环"""
        self._running = True
        self.AAXW_CLASS_LOGGER.info(f"Agent {self.name} SPTA 状态机开始运行...")
        
        now_state: AgentSPTAState|None = None
        now_thing: AgentThing|None = None
        
        ###
        # 核心agent-loop。
        ###
        while self._running:
            try:
                #TODO 暂时每次循环只能先为None，暂时不提供强制连续重入
                now_state=None 
                now_thing=None
                ##

                # 从队列获取 Thing（只在没有待处理状态时获取）
                if now_state is None:
                    try:
                        now_thing:AgentThing|None = await asyncio.wait_for(self.stemQueue.get(), timeout=1.0)
                        self.AAXW_CLASS_LOGGER.info(f"[Thing] 获取新 Thing: {now_thing.thing_id}, rerun_count={now_thing.rerun_count}")
                        # if not isinstance(now_thing, AgentThing): 
                        #     self.AAXW_CLASS_LOGGER.warning(f"队列获取的不是 AgentThing: {type(now_thing)}")
                        #     now_thing = None
                        #     continue
                        if not now_thing or now_thing.is_done(): # 前置过滤
                            # 已完成，直接跳过
                            self.AAXW_CLASS_LOGGER.warning(f"[Thing] thing_id:{now_thing.thing_id} 获得了一个已完成的Thing，跳过")
                            now_thing = None
                            continue
                        # 
                        now_state = now_thing.attach_state(now_state)
                        #
                        if now_thing.is_ready_rerun(): #是否来源就是rerun过来的。
                            now_thing.increment_rerun_count()
                            #马上让他不是rerun状态
                            now_state.current_message = now_thing.pop_rerun_message()
                        now_state.transition_to(AgentSPTAState.SENSING)

                    except asyncio.TimeoutError:
                        # 队列为空，短暂让渡控制权
                        await asyncio.sleep(3)
                        continue
                
                # 根据 current_state 进行状态流转
                if now_state.current_state == AgentSPTAState.SENSING:
                    now_state = await self.onSensing(now_state)
                    if not self._running: break
                    
                if now_state and now_state.current_state == AgentSPTAState.PERCEIVING:
                    now_state = await self.onPerceiving(now_state)
                    if not self._running: break
                    
                if now_state and now_state.current_state == AgentSPTAState.THINKING:
                    now_state = now_state.transition_to(AgentSPTAState.ACTING)
                    if not self._running: break
                    
                if now_state and now_state.current_state == AgentSPTAState.ACTING:
                    now_state = await self.onActing(now_state)
                    if not self._running: break
                    
                # END 状态处理
                if now_state and now_state.current_state == AgentSPTAState.END:
                    # now_thing = now_state.get_thing()
                    if now_thing and not now_thing.is_done():
                        if now_thing.is_ready_rerun():
                            # 需要 rerun，重新放回队列
                            self.AAXW_CLASS_LOGGER.debug(
                                f"[Thing] thing_id:{now_thing.thing_id} 准备 rerun")
                            await self.stemQueue.put(now_thing)
                            #**比较重要**
                            now_thing = None #finally不再处理。
                        else:
                            # 正常结束，设置 result 并关闭
                            if now_thing.result_message is None: #放入当前消息作为结果
                                now_thing.set_result(now_state.current_message)
                            now_thing.mark_done()
                            self.AAXW_CLASS_LOGGER.info(f"[Thing] thing_id:{now_thing.thing_id} 已关闭")
                            
                        # 用 finally兜底
                        # else:
                        #     # 正常结束，设置 result 并关闭
                        #     thing.set_result(thing.result_message)
                        #     self.AAXW_CLASS_LOGGER.info(f"Thing {thing.thing_id} 已关闭")
                # 兜底-正常流程
                if now_thing and not now_thing.is_done() :
                    if now_thing.result_message is None: #放入当前消息作为结果
                        now_thing.set_result(now_state.current_message)
                    now_thing.mark_done()
                
            except Exception as e:
                self.AAXW_CLASS_LOGGER.warning(
                    f"状态机执行异常：{e}, traceback=\n{traceback.format_exc()}", exc_info=True)
                
                # 直接关闭 thing
                if now_thing and not now_thing._done:
                    # now_thing.clear_rerun()
                    now_thing.set_exception(e)
                    now_thing.mark_done()
                    self.AAXW_CLASS_LOGGER.warning(f"[Thing] thing_id:{now_thing.thing_id} 因异常关闭")
                
                now_state = None
                now_thing = None
                await asyncio.sleep(5)
            finally: #兜底2 finally兜底
                if now_thing :
                    # 一个兜底处理。
                    srcd=now_thing.set_result_check_done(now_thing.result_message)
                    self.AAXW_CLASS_LOGGER.debug(
                        f"[Thing] thing_id:{now_thing.thing_id} ，兜底处理结果={srcd}")
                now_state = None
                now_thing = None
                await asyncio.sleep(0.1)
        
        self._running = False
        self.AAXW_CLASS_LOGGER.warning(f"Agent {self.name} SPTA 状态机已停止")

    async def onSensing(self, sptaState: AgentSPTAState) -> AgentSPTAState:
        """
        Sensing 状态 - 感知阶段，处理已获取的 AgentThing
        
        Args:
            sptaState: 已有的状态对象（AgentThing）
            
        Returns:
            AgentSPTAState（设置好 current_state 的状态对象）
        """
        thing = sptaState.get_thing()
        
        if not thing:
            return sptaState.transition_to(AgentSPTAState.END)

        # 提取消息内容
        if thing.thing_type == ThingType.MESSAGE or thing.thing_type == ThingType.ENV:
            message = thing.reception_message 
        elif thing.thing_type == ThingType.INNER: #外层应该已经取出message
            message = sptaState.current_message
        
        if not message or (isinstance(message, str) and not message.strip()):
            self.AAXW_CLASS_LOGGER.warning("Thing 不含有有效消息")
            return sptaState.transition_to(AgentSPTAState.END)
        
        if isinstance(message, str):
            message = ASMsg(name="user", content=message, role="user")

        sptaState.current_event = thing
        sptaState.current_message = message
        
        if thing.thing_type == ThingType.INNER:
            if isinstance(message, ASMsg):
                message_content = message.content if isinstance(message.content, str) else str(message.content)
            else:
                message_content = str(message)
            
            msg_hint = ASMsg(
                    name="system",
                    content=(
                        "<system-hint>之前已经执行了一些操作或工具调用，"
                        "请根据之前的操作结果，继续执行。如果步骤操作失败或未完成考虑继续执行。"
                        "如果已经成功完成，请小结并返回小结结果。"
                        f"前一步结果如下：{message_content}"
                        "</system-hint>"
                    ),
                    role="system",
            )
            message = msg_hint
            sptaState.current_message = message
        
        if self.memory and message:
            await self.memory.add(message)
        
        self.AAXW_CLASS_LOGGER.info(f"SENSING: {message} (from {thing.thing_source}, type={thing.thing_type.value})")

        if thing.thing_type == ThingType.MESSAGE:
            msgstr = str(message.content)
            if msgstr == "/stop":
                thing.mark_done()
                sptaState.agent.stop_runtime()
                return sptaState.transition_to(AgentSPTAState.END)
            msg_len = len(msgstr.strip())
            if msg_len < 5:
                self.AAXW_CLASS_LOGGER.info(f"消息较短 ({msg_len}字符): DIRECTNESS")
                return sptaState.transition_to(AgentSPTAState.ACTING)
            else:
                self.AAXW_CLASS_LOGGER.info(f"消息较长 ({msg_len}字符): PERCEPTION")
                return sptaState.transition_to(AgentSPTAState.PERCEIVING)

        if self._current_reflex_mode == SensoryReflexMode.DIRECTNESS:
            return sptaState.transition_to(AgentSPTAState.ACTING)
        elif self._current_reflex_mode == SensoryReflexMode.PERCEPTION:
            return sptaState.transition_to(AgentSPTAState.PERCEIVING)
        else:
            return sptaState.transition_to(AgentSPTAState.PERCEIVING)

    async def onPerceiving(self, sptaState: AgentSPTAState) -> AgentSPTAState:
        """Perceiving 状态 - 认知阶段，调用 LLM"""
        self.AAXW_CLASS_LOGGER.info("PERCEIVING: 调用模型")
        
        # Thing 本身就是状态容器
        # thing.current_state = AgentSPTAState.PERCEIVING

        # 获取当前的 AgentThing
        # thing = sptaState if isinstance(sptaState, AgentThing) else sptaState.current_event

        if not self.model:
            self.AAXW_CLASS_LOGGER.warning("没有配置模型")
            sptaState.current_state = AgentSPTAState.END
            return sptaState

        try:
            # 获取历史消息
            history_msgs = []
            if self.memory:
                history_msgs = await self.memory.get_memory()
            
            # **在思考前就参考计划提示**
            # 添加 Plan Hint 到消息中
            hint_msg = None
            if self.plan_notebook:
                # self.plan_notebook.current_plan.is_completed()
                hint_msg = await self.plan_notebook.get_current_hint() #已经完成了计划会返回 内容么：似乎也会，是提示可以考虑用 plan。
                self.AAXW_CLASS_LOGGER.warning(f"当前计划提示：{hint_msg}")
                if hint_msg:
                    await self.print(hint_msg)
                    await self.memory.add(hint_msg, marks='hint')
                    # 将 hint 也加入历史消息，让它能进入 prompt
                    history_msgs.append(hint_msg)
            
            prompt = self._build_prompt(sptaState, history_msgs)

            if self.formatter:
                formatted_msgs = await self.formatter.format([
                    ASMsg(name="system", content=self.sys_prompt, role="system"),
                    # *history_msgs, # 已经拼入自己的 prompt。这里不用放入？
                    ASMsg(name="user", content=prompt, role="user"),
                ])
            else:
                formatted_msgs = [
                    {"role": "system", "content": self.sys_prompt},
                    *[
                        {"role": m.role, "content": m.content if isinstance(m.content, str) else str(m.content)}
                        for m in history_msgs
                    ],
                    {"role": "user", "content": prompt},
                ]

            # 打印输入消息
            self.AAXW_CLASS_LOGGER.debug(
                f"PERCEIVING 调用模型前，输入（不包含toolsSchemas）：{formatted_msgs}")
            
            toolsSchemas = self.toolkit.get_json_schemas() if self.toolkit else None
            
            # ex.ollama 模型的调用参数
            # messages (`list[dict]`):
            #     A list of dictionaries, where `role` and `content` fields are
            #     required, and `name` field is optional.
            # tools (`list[dict]`, default `None`):
            #     The tools JSON schemas that the model can use.
            # tool_choice (`Literal["auto", "none", "required"] | str \
            #     | None`, default `None`):
            #     Ollama doesn't support `tool_choice` argument yet.
            # structured_model (`Type[BaseModel] | None`, default `None`):
            #     A Pydantic BaseModel class that defines the expected structure
            #     for the model's output.
            # **kwargs (`Any`):
            #     The keyword arguments for Ollama chat completions API,
            #     e.g. `think`etc. Please refer to the Ollama API
            #     documentation for more details.
            response = await self.model(
                messages=formatted_msgs,
                tools=toolsSchemas,
                # tool_choice="auto" if tools else None, #ollama 不支持 tool_choice，这段不要删除
                # structured_model = None,
            )

            msg = None
            if self.model.stream:
                msg = ASMsg(name=self.name, content=[], role="assistant")

                # 流式输出，chunk.content 本身已经是累加的结果
                async for chunk in response:
                    if hasattr(chunk, 'content'):
                        # 直接使用 chunk.content，它已经是累加的完整内容
                        if isinstance(chunk.content, list):
                            msg.content = chunk.content
                        elif isinstance(chunk.content, str):
                            msg.content = [{'type': 'text', 'text': chunk.content}]

                    await self.print(msg, False)

                # 最后一次打印，标记为最后一条消息
                await self.print(msg, True)
                
                # 将完整的 ASMsg 对象传递给 onActing
                sptaState.current_message = msg
                
                self.AAXW_CLASS_LOGGER.info(f"模型响应（流式输出）: {str(msg.content)[:200]}...")

            else:
                if hasattr(response, 'content'):
                    raw = response.content
                    if isinstance(raw, list):
                        content = '\n'.join(b.get('text', '') for b in raw if b.get('type') == 'text')
                    else:
                        content = str(raw)
                else:
                    content = str(response)

                self.AAXW_CLASS_LOGGER.info(f"模型响应（非流式输出）: {content[:200]}...")

                msg = ASMsg(name=self.name, content=content, role="assistant")
                
                await self.print(msg, True)
                # 将完整的 ASMsg 对象传递给 onActing
                
            sptaState.current_message = msg

            #写入 memory
            if sptaState.current_message and self.memory:
                await self.memory.add(sptaState.current_message)
            
            # 调用 LLM 后清理 hint（类似 ReActAgent）
            # 保证 hint 只使用一次，下次 onPerceiving 时会重新添加新的 hint
            await self.memory.delete_by_mark(mark='hint')
            
            # 注意：工具调用的解析在 onActing 中进行，这里不做处理
            sptaState.current_state = AgentSPTAState.THINKING
            return sptaState

        except Exception as e:
            self.AAXW_CLASS_LOGGER.error(f"PERCEIVING 异常：{e}")
            import traceback
            traceback.print_exc()
            sptaState.current_state = AgentSPTAState.END
            return sptaState

    async def onActing(self, sptaState: AgentSPTAState) -> AgentSPTAState:
        """Acting 状态 - 行动阶段"""
        self.AAXW_CLASS_LOGGER.debug("ACTING: 执行动作")

        ##
        # **重要:as原生reactagent的参考结束当次tick的逻辑，以及重入的逻辑。（不要随意删除）**
        # 循环中的继续与退出条件：（TODO 条件参考，text文本暂时可不考）
        #   如果执行了tools有结构化输出，且有text文本返回，就直接跳出循环，去返回信息。
        #   如果执行了tools有结构化输出没有text文本，则生成一个msg_hint，放入memory。
        #       ->这个会循环进入再一次loop的reasoning动作。（同时要求不在调用tool，tool_choice=“none”）
        #   如果执行了tools没有结构化输出，则生成一个msg_hint（提示需要结构化输出），放入memory。
        #       ->这个会循环进入再一次loop的reasoning动作。（同时要求调用tool，tool_choice=“required”）
        #   过程中有msg_hint 则根据开关‘打印’/输出msg_hint。
        #   如果没有执行tools，则直接把reasoning后的返回作为relpy_msg。
        #
        # 本程序先实现：
        #   1. 是否需要执行tools调用
        #   2. 如果是tools调用则：
        #       - 生成msg(可以一种hint)，放入thing的next_todo中。
        #       - 结束本轮loop-tick
        #   3. 如果不是tools调用，则直接结束thing，然后结束本轮loop-tick。
        #       -（FIXME 这里有个问题，as的plan可能还没完全执行完。）
        #
        ##

        # 从 current_message 获取完整的 ASMsg 对象
        or_msg = sptaState.current_message
        if not or_msg:
            self.AAXW_CLASS_LOGGER.warning("没有获取到模型响应")
            sptaState.current_state = AgentSPTAState.END
            return sptaState
        


        # 解析是否有工具调用
        tool_calls = self._extract_tool_calls(or_msg)
        thing: AgentThing = sptaState if isinstance(sptaState, AgentThing) else sptaState.current_event
        if tool_calls:
            self.AAXW_CLASS_LOGGER.debug(
                f"已获取工具调用，完整信息：{json.dumps(tool_calls, ensure_ascii=False, indent=2)}",
                extra={AAXWLoggerJsonFormatFilter.HAS_POTENTIAL_JSON_KEY: True}
            )

            # 批量执行工具调用，收集所有结果
            all_tool_result_messages: list[ASMsg] = []
            
            last_result_msg = None
            for tool_call in tool_calls:
                tool_name = tool_call.get("name", "unknown")
                tool_args = tool_call.get("input", {})
                
                self.AAXW_CLASS_LOGGER.warning(f"执行工具：{tool_name}, 参数：{tool_args}")
                
                # 调用工具 返回的是 toolreponse 以及其异步生成器/协程。
                tool_result = await self.toolkit.call_tool_function(tool_call)
                
                
                # 处理工具结果（可能是异步生成器）
                result_content = []
                if hasattr(tool_result, '__aiter__'):
                    # 异步的话就等待结束
                    async for chunk in tool_result:
                        if hasattr(chunk, 'content'):
                            result_content = chunk.content
                else:
                    result_content = tool_result
                
                self.AAXW_CLASS_LOGGER.info(f"工具结果：{str(result_content)[:200]}...")
                
                # 创建工具结果消息
                tool_result_msg = ASMsg(
                    name="system",
                    content=[{
                        "type": "tool_result",
                        "id": tool_call.get("id", ""),
                        "name": tool_name,
                        "output": result_content,
                    }],
                    role="system"
                )
                
                # 收集工具结果消息
                all_tool_result_messages.append(tool_result_msg)
                # 放入 memory
                if self.memory:  await self.memory.add(tool_result_msg)
                # 调用 print() 放入 msg_queue，让界面通道或控制台可以看到工具结果
                await self.print(tool_result_msg, True)
                
                last_result_msg = tool_result_msg
                
                
                
            #最后一个工具调用的结果，作为当前消息
            sptaState.current_message=last_result_msg

            #  设置为 ready_to_rerun 状态，并检测如果超过最大重入次数则不rerun
            #  设置 rerun 消息，让 END 状态统一处理
            if thing.ready_to_rerun_and_check_count(sptaState.current_message):
                # 来源为工具执行
                thing.thing_source = "tool_use"
            else:
                thing.result_message = sptaState.current_message
                self.AAXW_CLASS_LOGGER.warning(
                    f"[thing] {thing.thing_id} 已经超过最大rerun(重入)次数，不再rerun，直接结束Thing并将返回：{sptaState.current_message}")
                
            sptaState.current_state = AgentSPTAState.END
            return sptaState
        #
        # 没有工具调用，正常返回文本响应（工具调用会直接rerun，即便同时有文本内容也只会进入memory，这里也不会处理到。）
        # TODO 可能有些情况不是工具调用，也需要rerun，需要特殊处理。比如，结构化反馈？
        # 
        # **已仔细处理什么时候Thing完成，即没有rerun的情况，以及异常情况退出，外部主动cancel的情况。
        # 
        # Thing结束动作在外层兜底处理。
        if thing:
            thing.set_result(or_msg)
            self.AAXW_CLASS_LOGGER.info(f"[thing] {thing.thing_id} 结束：{thing.result_message}")
        
        sptaState.current_state = AgentSPTAState.END
        return sptaState

    def _extract_tool_calls(self, msg: ASMsg) -> list:
        """从模型响应中提取工具调用"""
        if not hasattr(msg, 'content') or not msg.content:
            return []
        
        content = msg.content
        if isinstance(content, list):
            tool_calls = []
            for block in content:
                if isinstance(block, dict) and block.get('type') == 'tool_use':
                    tool_calls.append(block)
            return tool_calls
        return []

    def _build_prompt(self, state: AgentSPTAState, history_msgs: list = None) -> str:
        """构建提示词"""
        tools_desc = self.toolkit.get_agent_skill_prompt() or "无可用技能"
        
        # 构建历史消息部分
        history_str = ""
        if history_msgs:
            history_lines = []
            for msg in history_msgs[-10:]:  # 最多保留最近 10 条
                role_name = msg.name if hasattr(msg, 'name') else msg.role
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                history_lines.append(f"{role_name}: {content}")
            if history_lines:
                history_str = "\n".join(history_lines)
        
        prompt = f"""# 角色
{self.life_goal or "你是一个智能助手"}

# 可用技能
{tools_desc}

# 信息历史（工作记忆）
{history_str if history_str else "无"}

# 当前消息:
{state.current_message}

请根据对话历史和当前消息，给出合适的回复。
"""
        self.AAXW_CLASS_LOGGER.debug(f"已构建的提示词：{prompt[:1000]}...")
        return prompt

    async def observe(self, msg: ASMsg | list[ASMsg] | None) -> None:
        """接收消息"""
        if self.memory:
            await self.memory.add(msg)

    def sense_message(self, message: str, source: str = "user", thing_type: ThingType = ThingType.MESSAGE) -> AgentThing:
        """
        发送消息到 Agent 并返回 AgentThing（Future 模式）
        
        Args:
            message: 消息内容
            source: 消息来源（默认 "user"）
            thing_type: Thing 类型（默认 MESSAGE）
            
        Returns:
            AgentThing 对象，可通过 result_async() 等待结果
        """
        asmsg = None
        if message and message.strip():
            asmsg = ASMsg(name="user", content=message, role="user")
        
        thing = AgentThing(
            reception_message=asmsg,
            current_message=asmsg,
            thing_type=thing_type,
            thing_source=source,
        )
        
        asyncio.create_task(self.stemQueue.put(thing))
        
        return thing

    async def start_runtime(self):
        """启动自治运行时"""
        if self._running:
            return
        self._running = True
        self._runtime_task = asyncio.create_task(self._run())
        self.AAXW_CLASS_LOGGER.info(f"Agent {self.name} 运行时已启动")

    async def stop_runtime(self):
        """停止运行时"""
        self._running = False
        if self._runtime_task:
            self._runtime_task.cancel()
            try:
                await self._runtime_task
            except asyncio.CancelledError:
                pass
        self.AAXW_CLASS_LOGGER.info(f"Agent {self.name} 运行时已停止")

# TODO 增加 Plan 实现与调试 
# https://doc.agentscope.io/zh_CN/tutorial/task_plan.html
async def main():
    print("=" * 50)
    print("SPTAgent 命令行交互测试")
    print("=" * 50)
    print("输入消息与 Agent 对话，输入 /quit 或 /exit 退出")
    print("=" * 50)

    print("\n初始化 Agent...")
    model = create_ollama_model("qwen3.5:9b", stream=True,enable_thinking=True)
    formatter = create_ollama_formatter()
    toolkit = Toolkit()
    # 注册 Python 代码执行工具
    toolkit.register_tool_function(execute_python_code)
    # 注册 Shell 命令执行工具
    toolkit.register_tool_function(execute_shell_command)
    memory = InMemoryMemory()

    # 创建 PlanNotebook
    plan_notebook = PlanNotebook()

    # 注册 Plan 变化 Hook - 打印橙色信息
    async def on_plan_changed(notebook, plan):
        if plan:
            reset = "\033[0m"
            orange = "\033[38;5;208m"
            print(f"\n{orange}[Plan Hook]{reset} 计划已更新：{plan.name}")
            print(f"{orange}[Plan Hook]{reset} 计划状态：{plan.state}")
            print(f"{orange}[Plan Hook]{reset} 子任务数：{len(plan.subtasks)}")
            for idx, subtask in enumerate(plan.subtasks):
                print(f"{orange}[Plan Hook]{reset}   [{idx}] {subtask.state}: {subtask.name}")
            print()

    plan_notebook.register_plan_change_hook("console_logger", on_plan_changed)

    agent = SPTAAgent(
        name="Assistant",
        model=model,
        memory=memory,
        toolkit=toolkit,
        formatter=formatter,
        sys_prompt="你是一个友好的 AI 助手",
        life_goal="你是一个友好、有帮助的 AI 助手",
        max_iters=10,
        plan_notebook=plan_notebook,
    )

    print("Agent 已启动\n")
    print("输入消息与 Agent 对话，输入 /quit 退出")
    print("=" * 50)

    # 启动运行时
    await agent.start_runtime()
    
    try:
        while True:
            try:
                sys.stdout.write("你:")
                sys.stdout.flush()
                user_input = input()
            except EOFError:
                print("\n收到 EOF，正在退出...")
                break
            
            if not user_input:
                continue

            if user_input.lower() in ["/quit", "/exit", "/q"]:
                print("\n正在退出...")
                break

            if user_input.lower() in ["/clear", "/c"]:
                memory.clear()
                print("对话历史已清除")
                continue

            if user_input.lower() in ["/history", "/h"]:
                history = await memory.get_memory()
                print(f"\n--- 对话历史 ({len(history)} 条) ---")
                for msg in history:
                    print(f"{msg.name}: {msg.content[:100]}...")
                print("--- 历史结束 ---\n")
                continue

            # Plan 调试命令
            if user_input.lower() == "/plan":
                if agent.plan_notebook and agent.plan_notebook.current_plan:
                    print(f"\n--- 当前计划 ---")
                    print(agent.plan_notebook.current_plan.to_markdown(detailed=True))
                    print("--- 计划结束 ---\n")
                else:
                    print("\n当前没有活动计划\n")
                continue

            if user_input.lower() == "/create_plan":
                # 创建一个示例计划
                subtasks = [
                    SubTask(
                        name="分析需求",
                        description="分析用户提出的复杂任务需求",
                        expected_outcome="清晰的任务分解和执行计划",
                    ),
                    SubTask(
                        name="执行第一步",
                        description="按照计划执行第一个子任务",
                        expected_outcome="完成第一个子任务的结果",
                    ),
                    SubTask(
                        name="执行第二步",
                        description="按照计划执行第二个子任务",
                        expected_outcome="完成第二个子任务的结果",
                    ),
                    SubTask(
                        name="总结结果",
                        description="汇总所有子任务的结果",
                        expected_outcome="完整的任务完成报告",
                    ),
                ]
                await agent.plan_notebook.create_plan(
                    name="复杂任务执行计划",
                    description="用于执行复杂任务的多步骤计划",
                    expected_outcome="所有子任务完成并汇总结果",
                    subtasks=subtasks,
                )
                print("\n已创建示例计划，使用 /plan 查看\n")
                continue

            if user_input.lower() == "/finish_subtask":
                # 完成第一个 in_progress 的子任务
                if agent.plan_notebook and agent.plan_notebook.current_plan:
                    for idx, subtask in enumerate(agent.plan_notebook.current_plan.subtasks):
                        if subtask.state == "in_progress":
                            await agent.plan_notebook.finish_subtask(idx, "子任务已完成")
                            print(f"\n子任务 {idx} 已标记为完成\n")
                            break
                    else:
                        print("\n没有正在执行的子任务\n")
                else:
                    print("\n当前没有活动计划\n")
                continue

            AAXW_MODULE_LOGGER.debug(f"用户输入：{user_input}")
            
            # 调用 agent() 方法（异步）
            response = await agent(ASMsg(name="user", content=user_input, role="user"))
            print(f"\n{agent.name}: {response.content}\n")

    except KeyboardInterrupt:
        print("\n\n收到中断信号，正在退出...")

    finally:
        await agent.stop_runtime()
        print("\nAgent 已停止，测试结束")


if __name__ == "__main__":
    asyncio.run(main())
