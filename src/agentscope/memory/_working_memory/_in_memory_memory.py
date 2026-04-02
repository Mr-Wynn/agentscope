# -*- coding: utf-8 -*-
"""The in-memory storage module for memory storage.

该模块实现了基于内存（Python 列表）的工作记忆（Working Memory）存储。

核心设计思路：
- InMemoryMemory 是 MemoryBase 的具体实现，所有消息均存储在进程内存中，
  无需外部数据库，适合单次会话、测试或轻量级场景。
- 内部数据结构为 list[tuple[Msg, list[str]]]：
    - 每个元素是一个二元组 (msg, marks)，
      其中 msg 是 Msg 消息对象，marks 是该消息所携带的标签列表。
- 标签（mark）机制：每条消息可以打上任意数量的字符串标签，用于灵活的过滤、
  分组和批量操作（如按轮次、按来源等）。
- 通过 state_dict() / load_state_dict() 支持状态序列化与恢复，可用于持久化
  会话历史。
- 继承自 MemoryBase（StateModule 子类），天然支持嵌套状态管理。

使用示例（Usage Example）：

    import asyncio
    from agentscope.message import Msg
    from agentscope.memory._working_memory._in_memory_memory import (
        InMemoryMemory,
    )

    async def main():
        memory = InMemoryMemory()

        # 1. 添加消息（不带标签）
        msg1 = Msg("user", "Hello!", "user")
        msg2 = Msg("assistant", "Hi there!", "assistant")
        await memory.add([msg1, msg2])

        # 2. 添加消息（带标签，用于分组）
        msg3 = Msg("user", "What's the weather?", "user")
        await memory.add(msg3, marks="round_1")

        # 3. 获取全部消息
        all_msgs = await memory.get_memory()
        # => [msg1, msg2, msg3]

        # 4. 按标签过滤消息
        tagged_msgs = await memory.get_memory(mark="round_1")
        # => [msg3]

        # 5. 排除某标签的消息
        untagged_msgs = await memory.get_memory(exclude_mark="round_1")
        # => [msg1, msg2]

        # 6. 查看消息数量
        count = await memory.size()
        # => 3

        # 7. 更新标签（将 round_1 改为 round_2）
        await memory.update_messages_mark(
            new_mark="round_2", old_mark="round_1"
        )

        # 8. 按标签批量删除
        removed = await memory.delete_by_mark("round_2")
        # removed => 1

        # 9. 按消息 ID 删除
        removed = await memory.delete([msg1.id])
        # removed => 1

        # 10. 压缩摘要（由外部汇总逻辑写入，get_memory 时自动前置）
        await memory.update_compressed_summary("Earlier: user said hello.")
        msgs_with_summary = await memory.get_memory()
        # msgs_with_summary[0].content => "Earlier: user said hello."

        # 11. 状态序列化与恢复
        state = memory.state_dict()
        new_memory = InMemoryMemory()
        new_memory.load_state_dict(state)

        # 12. 清空所有消息
        await memory.clear()
        count = await memory.size()
        # => 0

    asyncio.run(main())
"""
from copy import deepcopy
from typing import Any

from ...message import Msg
from ._base import MemoryBase


class InMemoryMemory(MemoryBase):
    """基于内存（Python 列表）的工作记忆实现。

    所有消息存储在进程内存中，进程退出后数据丢失。适合：
    - 单次会话场景；
    - 测试与调试；
    - 不需要外部持久化的轻量级部署。

    内部结构：
        content: list[tuple[Msg, list[str]]]
            每个元素为 (消息对象, 标签列表)。标签可用于灵活的过滤与批量操作。

    继承自 MemoryBase（StateModule），支持 state_dict() / load_state_dict()
    进行状态序列化，以便会话历史的保存与恢复。
    """

    def __init__(self) -> None:
        """初始化内存存储。

        创建一个空的 content 列表，并将其注册为状态变量，以支持序列化。

        注意：content 中每个元素为 (Msg, list[str]) 二元组，
        但由于 Msg 本身非 JSON 原生序列化类型，state_dict() 中
        使用了自定义的 msg.to_dict() / Msg.from_dict() 进行处理。
        """
        super().__init__()
        # 核心存储结构：list of (Msg, marks) 二元组
        # Msg 是消息对象，marks 是该消息的标签列表（用于过滤与分组）
        self.content: list[tuple[Msg, list[str]]] = []

        # 将 content 注册为状态变量，以便 state_dict() 导出
        # 注意：content 序列化由 state_dict()/load_state_dict() 手动处理，
        # register_state 此处主要作占位声明，实际序列化逻辑已被重写。
        self.register_state("content")

    async def get_memory(
        self,
        mark: str | None = None,
        exclude_mark: str | None = None,
        prepend_summary: bool = True,
        **kwargs: Any,
    ) -> list[Msg]:
        """从内存中检索消息，支持按标签过滤和排除。

        检索流程：
        1. 若 mark 不为 None，只保留携带该标签的消息；
        2. 若 exclude_mark 不为 None，从结果中排除携带该标签的消息；
        3. 若 prepend_summary=True 且存在压缩摘要，在结果最前面插入一条
           角色为 "user" 的摘要消息。

        .. note:: 若同时提供 mark 和 exclude_mark，二者不应有重叠，
                  否则过滤结果可能为空。

        Args:
            mark (`str | None`, optional):
                用于过滤的标签。若为 None，返回所有消息。
            exclude_mark (`str | None`, optional):
                用于排除的标签。携带此标签的消息不会出现在结果中。
            prepend_summary (`bool`, defaults to True):
                是否在结果最前面插入压缩摘要消息（若摘要存在）。

        Raises:
            `TypeError`:
                若 mark 或 exclude_mark 不是字符串或 None。

        Returns:
            `list[Msg]`:
                检索到的消息列表。若启用摘要前置，第一条消息为摘要消息。

        Example::

            # 获取带有标签 "round_1" 的消息
            msgs = await memory.get_memory(mark="round_1")

            # 获取所有消息，但排除 "archived" 标签的消息
            msgs = await memory.get_memory(exclude_mark="archived")

            # 获取全部消息，不前置摘要
            msgs = await memory.get_memory(prepend_summary=False)
        """
        # 入参类型检查
        if not (mark is None or isinstance(mark, str)):
            raise TypeError(
                f"The mark should be a string or None, but got {type(mark)}.",
            )

        if not (exclude_mark is None or isinstance(exclude_mark, str)):
            raise TypeError(
                f"The exclude_mark should be a string or None, but got "
                f"{type(exclude_mark)}.",
            )

        # 第一步：按 mark 过滤（None 表示不过滤）
        filtered_content = [
            (msg, marks)
            for msg, marks in self.content
            if mark is None or mark in marks
        ]

        # 第二步：按 exclude_mark 排除（None 表示不排除）
        if exclude_mark is not None:
            filtered_content = [
                (msg, marks)
                for msg, marks in filtered_content
                if exclude_mark not in marks
            ]

        # 第三步：若需要且存在压缩摘要，在结果前插入摘要消息
        if prepend_summary and self._compressed_summary:
            return [
                Msg(
                    "user",
                    self._compressed_summary,
                    "user",
                ),
                *[msg for msg, _ in filtered_content],
            ]

        return [msg for msg, _ in filtered_content]

    async def add(
        self,
        memories: Msg | list[Msg] | None,
        marks: str | list[str] | None = None,
        allow_duplicates: bool = False,
        **kwargs: Any,
    ) -> None:
        """向内存中添加一条或多条消息，并可选地为其打上标签。

        添加逻辑：
        1. 若 memories 为 None，直接返回（不添加）；
        2. 单条消息自动转换为列表处理；
        3. 若 allow_duplicates=False（默认），根据消息 id 去重，已存在的消息
           不会被重复添加；
        4. 每条消息以 (deepcopy(msg), deepcopy(marks)) 形式存储，避免外部
           修改影响内存中的数据。

        Args:
            memories (`Msg | list[Msg] | None`):
                待添加的消息，可以是单条 Msg、Msg 列表或 None。
            marks (`str | list[str] | None`, optional):
                为所有待添加消息统一打上的标签。可以是单个字符串、字符串列表
                或 None（不打标签）。
            allow_duplicates (`bool`, defaults to `False`):
                是否允许重复添加（以消息 id 判断重复）。

        Raises:
            `TypeError`:
                若 marks 不是字符串、字符串列表或 None。

        Example::

            # 添加单条消息，不打标签
            await memory.add(Msg("user", "Hello!", "user"))

            # 添加多条消息，打上 "round_1" 标签
            await memory.add([msg1, msg2], marks="round_1")

            # 允许重复添加
            await memory.add(msg1, allow_duplicates=True)
        """
        if memories is None:
            return

        # 统一转为列表处理
        if isinstance(memories, Msg):
            memories = [memories]

        # 标准化 marks 为列表
        if marks is None:
            marks = []
        elif isinstance(marks, str):
            marks = [marks]
        elif not isinstance(marks, list) or not all(
            isinstance(m, str) for m in marks
        ):
            raise TypeError(
                f"The mark should be a string, a list of strings, or None, "
                f"but got {type(marks)}.",
            )

        # 去重：排除已存在（按 id 判断）的消息
        if not allow_duplicates:
            existing_ids = {msg.id for msg, _ in self.content}
            memories = [msg for msg in memories if msg.id not in existing_ids]

        # 深拷贝后存储，防止外部修改影响内存数据
        for msg in memories:
            self.content.append((deepcopy(msg), deepcopy(marks)))

    async def delete(
        self,
        msg_ids: list[str],
        **kwargs: Any,
    ) -> int:
        """按消息 ID 从内存中删除消息。

        Args:
            msg_ids (`list[str]`):
                要删除的消息 ID 列表。

        Returns:
            `int`:
                实际删除的消息数量。

        Example::

            removed = await memory.delete([msg1.id, msg2.id])
            # removed => 2（若两条消息均存在）
        """
        initial_size = len(self.content)
        # 保留 id 不在删除列表中的消息
        self.content = [
            (msg, marks)
            for msg, marks in self.content
            if msg.id not in msg_ids
        ]
        return initial_size - len(self.content)

    async def delete_by_mark(
        self,
        mark: str | list[str],
        **kwargs: Any,
    ) -> int:
        """按标签从内存中批量删除消息。

        删除所有携带指定标签的消息。若传入多个标签，对每个标签依次执行删除，
        即只要消息携带其中任意一个标签就会被删除。

        Args:
            mark (`str | list[str]`):
                要删除的标签，可以是单个字符串或字符串列表。

        Raises:
            `TypeError`:
                若 mark 不是字符串或字符串列表。

        Returns:
            `int`:
                实际删除的消息数量。

        Example::

            # 删除所有带 "round_1" 标签的消息
            removed = await memory.delete_by_mark("round_1")

            # 删除带 "round_1" 或 "round_2" 标签的消息
            removed = await memory.delete_by_mark(["round_1", "round_2"])
        """
        # 统一转为列表
        if isinstance(mark, str):
            mark = [mark]

        if isinstance(mark, list) and not all(
            isinstance(m, str) for m in mark
        ):
            raise TypeError(
                f"The mark should be a string or a list of strings, "
                f"but got {type(mark)} with elements of types "
                f"{[type(m) for m in mark]}.",
            )

        initial_size = len(self.content)
        # 对每个标签依次过滤，逐步缩减 content
        for m in mark:
            self.content = [
                (msg, marks) for msg, marks in self.content if m not in marks
            ]

        return initial_size - len(self.content)

    async def clear(self) -> None:
        """清空内存中的所有消息。

        Example::

            await memory.clear()
            count = await memory.size()
            # count => 0
        """
        self.content.clear()

    async def size(self) -> int:
        """获取内存中当前存储的消息数量。

        Returns:
            `int`:
                当前消息总数。

        Example::

            count = await memory.size()
            # count => 3
        """
        return len(self.content)

    async def update_messages_mark(
        self,
        new_mark: str | None,
        old_mark: str | None = None,
        msg_ids: list[str] | None = None,
    ) -> int:
        """统一的标签更新方法，支持添加、移除和替换标签。

        过滤逻辑（同时满足所有非 None 条件的消息才会被处理）：
        - 若 msg_ids 不为 None，只处理 id 在列表中的消息；
        - 若 old_mark 不为 None，只处理携带该旧标签的消息；

        操作逻辑：
        - new_mark 为 None：从匹配的消息中移除 old_mark；
        - new_mark 不为 None 且 old_mark 不为 None：将 old_mark 替换为
          new_mark；
        - new_mark 不为 None 且 old_mark 为 None：向匹配的消息添加 new_mark。

        Args:
            new_mark (`str | None`):
                新标签。若为 None，则执行移除操作（删除 old_mark）。
            old_mark (`str | None`, optional):
                旧标签，用于筛选目标消息。若为 None，则不按旧标签筛选。
            msg_ids (`list[str] | None`, optional):
                指定要更新的消息 ID 列表。若为 None，则不按 ID 筛选。

        Returns:
            `int`:
                实际被更新的消息数量。

        Example::

            # 将 "round_1" 标签替换为 "round_2"
            count = await memory.update_messages_mark(
                new_mark="round_2", old_mark="round_1"
            )

            # 为指定 ID 的消息添加 "important" 标签
            count = await memory.update_messages_mark(
                new_mark="important", msg_ids=[msg1.id]
            )

            # 移除所有消息的 "temp" 标签
            count = await memory.update_messages_mark(
                new_mark=None, old_mark="temp"
            )
        """
        updated_count = 0

        for idx, (msg, marks) in enumerate(self.content):
            # 若指定了 msg_ids，跳过不在列表中的消息
            if msg_ids is not None and msg.id not in msg_ids:
                continue

            # 若指定了 old_mark，跳过不携带该标签的消息
            if old_mark is not None and old_mark not in marks:
                continue

            if new_mark is None:
                # new_mark 为 None：移除 old_mark
                if old_mark in marks:
                    marks.remove(old_mark)
                    updated_count += 1
            else:
                # new_mark 不为 None：替换或添加标签
                if old_mark is not None and old_mark in marks:
                    # 先移除旧标签
                    marks.remove(old_mark)
                if new_mark not in marks:
                    # 再添加新标签（避免重复）
                    marks.append(new_mark)
                    updated_count += 1

            # 将更新后的 (msg, marks) 写回原位置
            self.content[idx] = (msg, marks)

        return updated_count

    def state_dict(self) -> dict:
        """将内存状态序列化为字典，以便持久化或传输。

        由于 content 中存储的是 Msg 对象（非 JSON 原生类型），此方法重写了
        父类的 state_dict()，手动将每条消息转换为字典格式。

        Returns:
            `dict`:
                包含以下键的状态字典：
                - ``_compressed_summary``: 压缩摘要字符串（继承自基类）；
                - ``content``: list of [msg_dict, marks]，其中 msg_dict 为
                  Msg.to_dict() 的结果，marks 为标签列表。

        Example::

            state = memory.state_dict()
            # state => {
            #     "_compressed_summary": "...",
            #     "content": [
            #         [{"name": "user", "content": "Hello!", ...}, []],
            #         ...
            #     ]
            # }
        """
        return {
            # 合并父类（MemoryBase/StateModule）的状态，包含 _compressed_summary
            **super().state_dict(),
            # 将 Msg 对象序列化为字典，marks 列表直接保留
            "content": [[msg.to_dict(), marks] for msg, marks in self.content],
        }

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> None:
        """从状态字典中恢复内存内容。

        兼容两种格式的历史数据：
        1. 新格式：[msg_dict, marks]（推荐，marks 为标签列表）；
        2. 旧格式：msg_dict（向后兼容，marks 默认为空列表）。

        Args:
            state_dict (`dict`):
                要加载的状态字典，通常由 state_dict() 方法生成。
            strict (`bool`, defaults to `True`):
                若为 True，当 state_dict 中缺少 "content" 键时抛出 KeyError。

        Raises:
            `KeyError`:
                当 strict=True 且 state_dict 中缺少 "content" 键时抛出。
            `ValueError`:
                当 content 中某条记录的格式既不是 [msg_dict, marks] 也不是
                msg_dict 时抛出。

        Example::

            state = memory.state_dict()

            new_memory = InMemoryMemory()
            new_memory.load_state_dict(state)
            # new_memory 现在与 memory 拥有相同的消息和摘要

            # strict=False：缺少 content 键时不报错
            new_memory.load_state_dict({}, strict=False)
        """
        if strict and "content" not in state_dict:
            raise KeyError(
                "The state_dict does not contain 'content' "
                "keys required for InMemoryMemory.",
            )

        # 恢复压缩摘要（若不存在则默认为空字符串）
        self._compressed_summary = state_dict.get("_compressed_summary", "")

        # 清空现有内容，准备重新加载
        self.content = []
        for item in state_dict.get("content", []):
            if isinstance(item, (tuple, list)) and len(item) == 2:
                # 新格式：[msg_dict, marks]
                msg_dict, marks = item
                msg = Msg.from_dict(msg_dict)
                self.content.append((msg, marks))

            elif isinstance(item, dict):
                # 旧格式（向后兼容）：仅 msg_dict，marks 默认为空列表
                msg = Msg.from_dict(item)
                self.content.append((msg, []))

            else:
                raise ValueError(
                    "Invalid item format in state_dict for InMemoryMemory.",
                )
