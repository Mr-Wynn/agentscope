# -*- coding: utf-8 -*-
"""The long-term memory base class.

文件概述
========
定义长期记忆（Long-Term Memory）的抽象接口 LongTermMemoryBase。

长期记忆 vs 工作记忆（Working Memory）
=======================================
| 维度         | Working Memory（短期）           | Long-Term Memory（长期）            |
|--------------|----------------------------------|-------------------------------------|
| 存储范围     | 当前会话的完整消息列表           | 跨会话的关键知识/经验/个人信息      |
| 容量限制     | LLM 上下文窗口大小               | 无限（外部向量数据库/知识库）       |
| 访问方式     | 直接取出全部消息                 | 语义检索（向量相似度/关键词）       |
| 生命周期     | 会话内有效                       | 跨会话持久化                        |
| 典型内容     | 完整对话记录                     | 用户偏好/工具经验/任务最佳实践      |

双接口设计
==========
LongTermMemoryBase 提供了两套互补的接口：

1. **开发者接口**（由开发者在 Agent 内部调用）：
   - `record(msgs, ...)` → 在每轮对话结束时，将关键内容存入长期记忆
   - `retrieve(msg, ...)` → 在每轮 LLM 调用前，根据当前上下文检索相关记忆

2. **工具接口**（暴露给 LLM/Agent 作为工具函数）：
   - `record_to_memory(thinking, content, ...)` → Agent 主动决定记录什么
   - `retrieve_from_memory(keywords, ...)` → Agent 主动检索需要的信息

   工具接口返回 ToolResponse，可以直接注册为 Toolkit 的工具函数，
   让 Agent 在 ReAct 循环中自主管理自己的长期记忆。

继承关系
========
    StateModule（状态序列化基类）
        └─ LongTermMemoryBase（本文件，长期记忆接口）
            ├─ Mem0LongTermMemory（基于 mem0ai 库）
            └─ ReMeLongTermMemoryBase（基于 reme-ai 库）
                  ├─ ReMeToolLongTermMemory（工具执行经验）
                  ├─ ReMeTaskLongTermMemory（任务执行经验）
                  └─ ReMePersonalLongTermMemory（用户个人偏好）

调用链路
========
Agent._reply() 或 Agent._observe()
    ├─ 每轮开始：long_term_memory.retrieve(current_msgs) → str
    │   → 将返回的字符串注入系统提示词，提供历史背景
    └─ 每轮结束：long_term_memory.record(output_msgs)
        → 将关键对话内容持久化到长期记忆

Agent 的 Toolkit（若注册了工具接口）
    ├─ record_to_memory(thinking, content) → ToolResponse
    └─ retrieve_from_memory(keywords, limit) → ToolResponse
"""

from typing import Any

from agentscope.message import Msg
from agentscope.module import StateModule
from agentscope.tool import ToolResponse


class LongTermMemoryBase(StateModule):
    """The long-term memory base class, which should be a time-series
    memory management system.

    The `record_to_memory` and `retrieve_from_memory` methods are two tool
    functions for agent to manage the long-term memory voluntarily. You can
    choose not to implement these two functions.

    The `record` and `retrieve` methods are for developers to use. For example,
    retrieving/recording memory at the beginning of each reply, and adding
    the retrieved memory to the system prompt.
    """

    async def record(
        self,
        msgs: list[Msg | None],
        **kwargs: Any,
    ) -> Any:
        """A developer-designed method to record information from the given
        input message(s) to the long-term memory."""
        raise NotImplementedError(
            "The `record` method is not implemented. ",
        )

    async def retrieve(
        self,
        msg: Msg | list[Msg] | None,
        limit: int = 5,
        **kwargs: Any,
    ) -> str:
        """A developer-designed method to retrieve information from the
        long-term memory based on the given input message(s). The retrieved
        information will be added to the system prompt of the agent."""
        raise NotImplementedError(
            "The `retrieve` method is not implemented. ",
        )

    async def record_to_memory(
        self,
        thinking: str,
        content: list[str],
        **kwargs: Any,
    ) -> ToolResponse:
        """Use this function to record important information that you may
        need later. The target content should be specific and concise, e.g.
        who, when, where, do what, why, how, etc.

        Args:
            thinking (`str`):
                Your thinking and reasoning about what to record
            content (`list[str]`):
                The content to remember, which is a list of strings.
        """
        raise NotImplementedError(
            "The `record_to_memory` method is not implemented. "
            "You can implement it in your own long-term memory class.",
        )

    async def retrieve_from_memory(
        self,
        keywords: list[str],
        limit: int = 5,
        **kwargs: Any,
    ) -> ToolResponse:
        """Retrieve the memory based on the given keywords.

        Args:
            keywords (`list[str]`):
                The keywords to search for in the memory, which should be
                specific and concise, e.g. the person's name, the date, the
                location, etc.
            limit (`int`, optional):
                The maximum number of memories to retrieve per search, i.e.,
                the number of memories to retrieve for each keyword. Defaults
                to 5.

        Returns:
            `list[Msg]`:
                A list of messages that match the keywords.
        """
        raise NotImplementedError(
            "The `retrieve_from_memory` method is not implemented. "
            "You can implement it in your own long-term memory class.",
        )
