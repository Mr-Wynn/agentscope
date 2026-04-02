# -*- coding: utf-8 -*-
"""The plan notebook class, used to manage the plan, providing hints and
tool functions to the agent.

文件概述
========
本文件定义了两个核心类：
1. `DefaultPlanToHint`：根据计划当前状态生成指导 Agent 下一步行动的提示文本（hint）
2. `PlanNotebook`：计划管理中枢，同时承担以下三重角色：
    - 给 Agent 注册可调用的工具函数（create_plan / finish_subtask 等）
    - 给 Agent 的推理循环注入 hint 消息（告诉 Agent 当前该做什么）
    - 维护计划生命周期（创建 → 执行 → 完成/放弃 → 归档到历史）

整体设计思路
============
AgentScope 的 ReActAgent 通过"推理 → 工具调用 → 推理"的循环完成任务。
PlanNotebook 通过两种机制让 Agent 能遵循计划完成复杂任务：

机制一：工具函数注册（Agent 主动调用）
  Agent 通过调用 create_plan / finish_subtask 等工具来创建、推进、完成计划。
  这些工具函数签名符合 AgentScope 的 ToolResponse 约定，LLM 可以直接调用。

机制二：hint 消息注入（被动引导）
  每次 Agent 推理前，ReActAgent 调用 get_current_hint()，
  把当前计划状态转成 <system-hint>...</system-hint> 文本注入 memory，
  LLM 在推理时能"看到"当前应该做什么，从而做出正确决策。

与 ReActAgent 的集成路径
========================
    ReActAgent.__init__()
        └─ plan_notebook.list_tools()            → 获取全部工具函数列表
             └─ toolkit.register_tool_function(tool, group_name="plan_related")

    ReActAgent._reasoning() [每次推理循环前]
        └─ plan_notebook.get_current_hint()      → 生成 hint
             └─ DefaultPlanToHint.__call__(current_plan)
        └─ memory.add(hint_msg, marks=HINT)       → 注入 memory

    LLM 调用 create_plan / finish_subtask 等
        └─ PlanNotebook.xxx() → 修改 current_plan → _trigger_plan_change_hooks()

    ReActAgent.reply() 结束时
        └─ 计划完成的 hint 消息（marks=HINT）被记忆压缩时自动清理

完整使用示例
============
    .. code-block:: python

        import asyncio
        from agentscope.plan import PlanNotebook
        from agentscope.agent import ReActAgent
        from agentscope.message import Msg

        # 1. 创建计划本，支持自定义存储（默认内存存储）
        notebook = PlanNotebook(max_subtasks=10)

        # 2. 注册计划变更钩子（例如前端刷新 UI）
        async def on_plan_changed(nb, plan):
            if plan:
                print(f"[Plan Updated] {plan.to_markdown()}")
            else:
                print("[Plan Cleared]")

        notebook.register_plan_change_hook("frontend_refresh", on_plan_changed)

        # 3. 挂载到 ReActAgent
        agent = ReActAgent(
            name="assistant",
            sys_prompt="You are a helpful assistant.",
            model_config_name="gpt-4o",
            plan_notebook=notebook,
            print_hint_msg=True,  # 开发调试时可打开，查看每次注入的 hint
        )

        # 4. Agent 会根据任务复杂度自动决定是否创建计划
        asyncio.run(agent(Msg("user", "帮我开发一个天气查询网页", "user")))
        # Agent 内部会调用：
        # 1. create_plan("开发天气查询网页", subtasks=[...])
        # 2. update_subtask_state(0, "in_progress")
        # 3. ...执行子任务...
        # 4. finish_subtask(0, "已完成 HTML 骨架搭建，文件路径：index.html")
        # 5. finish_subtask(1, "已完成 JS 逻辑，调用 OpenWeather API")
        # 6. finish_plan("done", "天气查询网页已完成，入口文件 index.html")
"""
from collections import OrderedDict
from typing import Callable, Literal, Coroutine, Any, Awaitable

from ._in_memory_storage import InMemoryPlanStorage
from ._plan_model import SubTask, Plan
from ._storage_base import PlanStorageBase
from .._utils._common import _execute_async_or_sync_func
from ..message import TextBlock, Msg
from ..module import StateModule
from ..tool import ToolResponse


class DefaultPlanToHint:
    """The default function to generate the hint message based on the current
    plan to guide the agent on next steps.

    工作原理
    --------
    `__call__(plan)` 方法根据 Plan 中子任务的状态分布，
    选择对应的模板字符串，填入计划内容后返回。
    最终输出被 `<system-hint>` 标签包裹，作为 user 角色消息
    注入 Agent 的记忆（memory），LLM 在推理时能看到这段引导文本。

    可替换性
    --------
    本类实现了 `Callable[[Plan | None], str | None]` 接口。
    用户可以传入任意符合该签名的函数/可调用对象来替代默认实现：

        .. code-block:: python

            def my_hint_generator(plan):
                if plan is None:
                    return "<system-hint>请先创建一个计划</system-hint>"
                return f"<system-hint>当前进度：{plan.state}</system-hint>"

            notebook = PlanNotebook(plan_to_hint=my_hint_generator)
    """

    # hint 消息的包裹标签，LLM 能识别这是系统引导，而非用户输入
    hint_prefix: str = "<system-hint>"
    hint_suffix: str = "</system-hint>"

    # 场景1：没有计划时，告诉 Agent 何时需要创建计划（复杂任务才需要）
    no_plan: str = (
        "If the user's query is complex (e.g. programming a website, game or "
        "app), or requires a long chain of steps to complete (e.g. conduct "
        "research on a certain topic from different sources), you NEED to "
        "create a plan first by calling 'create_plan'. Otherwise, you can "
        "directly execute the user's query without planning."
    )

    # 场景2：计划刚创建，所有子任务都是 todo，提示 Agent 激活第一个子任务
    at_the_beginning: str = (
        "The current plan:\n"
        "```\n"
        "{plan}\n"
        "```\n"
        "Your options include:\n"
        "- Mark the first subtask as 'in_progress' by calling "
        "'update_subtask_state' with subtask_idx=0 and state='in_progress', "
        "and start executing it.\n"
        "- If the first subtask is not executable, analyze why and what you "
        "can do to advance the plan, e.g. ask user for more information, "
        "revise the plan by calling 'revise_current_plan'.\n"
        "- If the user asks you to do something unrelated to the plan, "
        "prioritize the completion of user's query first, and then return "
        "to the plan afterward.\n"
        "- If the user no longer wants to perform the current plan, confirm "
        "with the user and call the 'finish_plan' function.\n"
    )

    # 场景3：有一个子任务正在进行中，提示 Agent 专注执行或完成该子任务
    # 占位符 {subtask_idx}/{subtask_name}/{subtask} 会在 __call__ 中填入具体内容
    when_a_subtask_in_progress: str = (
        "The current plan:\n"
        "```\n"
        "{plan}\n"
        "```\n"
        "Now the subtask at index {subtask_idx}, named '{subtask_name}', is "
        "'in_progress'. Its details are as follows:\n"
        "```\n"
        "{subtask}\n"
        "```\n"
        "Your options include:\n"
        "- Go on execute the subtask and get the outcome.\n"
        "- Call 'finish_subtask' with the specific outcome if the subtask is "
        "finished.\n"
        "- Ask the user for more information if you need.\n"
        "- Revise the plan by calling 'revise_current_plan' if necessary.\n"
        "- If the user asks you to do something unrelated to the plan, "
        "prioritize the completion of user's query first, and then return to "
        "the plan afterward."
    )

    # 场景4：有 done 的子任务，但当前无 in_progress（子任务间的空窗期）
    # 提示 Agent 把下一个 todo 子任务标记为 in_progress
    when_no_subtask_in_progress: str = (
        "The current plan:\n"
        "```\n"
        "{plan}\n"
        "```\n"
        "The first {index} subtasks are done, and there is no subtask "
        "'in_progress'. Now Your options include:\n"
        "- Mark the next subtask as 'in_progress' by calling "
        "'update_subtask_state', and start executing it.\n"
        "- Ask the user for more information if you need.\n"
        "- Revise the plan by calling 'revise_current_plan' if necessary.\n"
        "- If the user asks you to do something unrelated to the plan, "
        "prioritize the completion of user's query first, and then return to "
        "the plan afterward."
    )

    # 场景5：所有子任务都已 done/abandoned，提示 Agent 调用 finish_plan 收尾
    at_the_end: str = (
        "The current plan:\n"
        "```\n"
        "{plan}\n"
        "```\n"
        "All the subtasks are done. Now your options are:\n"
        "- Finish the plan by calling 'finish_plan' with the specific "
        "outcome, and summarize the whole process and outcome to the user.\n"
        "- Revise the plan by calling 'revise_current_plan' if necessary.\n"
        "- If the user asks you to do something unrelated to the plan, "
        "prioritize the completion of user's query first, and then return to "
        "the plan afterward."
    )

    def __call__(self, plan: Plan | None) -> str | None:
        """Generate the hint message based on the input plan to guide the
        agent on next steps.

        根据计划当前状态，选择合适的提示模板生成 hint 字符串。
        最终用 hint_prefix/hint_suffix 包裹，由 get_current_hint() 转成 Msg。

        Args:
            plan (`Plan | None`):
                The current plan, used to generate the hint message.

        Returns:
            `str | None`:
                The generated hint message, or None if the plan is None or
                there is no relevant hint.

        状态分支逻辑
        ------------
        - plan is None              → no_plan（无计划时的通用提示）
        - 全部 todo                 → at_the_beginning
        - 有 in_progress            → when_a_subtask_in_progress（含详细子任务信息）
        - 全部 done/abandoned       → at_the_end
        - 有 done 但无 in_progress  → when_no_subtask_in_progress
        - 其他情况（如计划已完成）   → hint=None（不注入 hint）
        """
        if plan is None:
            hint = self.no_plan

        else:
            # Count the number of subtasks in each state
            n_todo, n_in_progress, n_done, n_abandoned = 0, 0, 0, 0
            in_progress_subtask_idx = None
            for idx, subtask in enumerate(plan.subtasks):
                if subtask.state == "todo":
                    n_todo += 1

                elif subtask.state == "in_progress":
                    n_in_progress += 1
                    in_progress_subtask_idx = idx

                elif subtask.state == "done":
                    n_done += 1

                elif subtask.state == "abandoned":
                    n_abandoned += 1

            hint = None
            if n_in_progress == 0 and n_done == 0:
                # All subtasks are todo
                hint = self.at_the_beginning.format(
                    plan=plan.to_markdown(),
                )

            elif n_in_progress > 0 and in_progress_subtask_idx is not None:
                # One subtask is in_progress
                # to_markdown(detailed=True) 会输出子任务的描述/预期产出/创建时间等
                hint = self.when_a_subtask_in_progress.format(
                    plan=plan.to_markdown(),
                    subtask_idx=in_progress_subtask_idx,
                    subtask_name=plan.subtasks[in_progress_subtask_idx].name,
                    subtask=plan.subtasks[in_progress_subtask_idx].to_markdown(
                        detailed=True,
                    ),
                )

            elif n_done + n_abandoned == len(plan.subtasks):
                # All subtasks are done or abandoned
                hint = self.at_the_end.format(
                    plan=plan.to_markdown(),
                )

            elif n_in_progress == 0 and n_done > 0:
                # No subtask is in_progress, and some subtasks are done
                hint = self.when_no_subtask_in_progress.format(
                    plan=plan.to_markdown(),
                    index=n_done,
                )

        if hint:
            return f"{self.hint_prefix}{hint}{self.hint_suffix}"

        return hint


class PlanNotebook(StateModule):
    """The plan notebook to manage the plan, providing hints and plan related
    tool functions to the agent.

    职责说明
    --------
    PlanNotebook 是整个计划系统的核心控制器，承担三重角色：

    角色一：工具提供方（Tool Provider）
      通过 list_tools() 向 Agent 暴露 8 个工具函数（create_plan、finish_subtask 等），
      这些函数会被 ReActAgent 注册到 Toolkit，供 LLM 在推理时直接调用。
      工具分三组：
        - 计划管理：create_plan、revise_current_plan、finish_plan
        - 子任务管理：update_subtask_state、finish_subtask、view_subtasks
        - 历史管理：view_historical_plans、recover_historical_plan

    角色二：推理引导方（Hint Injector）
      通过 get_current_hint() 生成基于当前计划状态的引导消息，
      由 ReActAgent._reasoning() 在每次推理前注入 memory，
      使 LLM 在推理时能看到"当前该做什么"的明确指引。

    角色三：生命周期管理方（Lifecycle Manager）
      - current_plan：维护当前活跃计划（同一时刻只有一个）
      - storage：存储历史已完成/放弃的计划（默认内存，可替换为持久化）
      - _plan_change_hooks：状态变更时触发外部回调（如前端 UI 刷新）

    状态序列化
    ----------
    继承自 StateModule，通过 register_state() 对 current_plan 注册自定义
    序列化/反序列化逻辑，支持 Agent 状态的完整持久化和恢复：

        current_plan → model_dump() → JSON
        JSON → Plan.model_validate() → current_plan

    与 meta_tool 的集成
    -------------------
    ReActAgent 的 enable_meta_tool 参数影响工具注册方式：
    - enable_meta_tool=True（默认）：
      计划工具归入 "plan_related" 工具组，Agent 需先激活该工具组才能使用。
      适合需要 Agent 自主判断何时进入计划模式的场景。
    - enable_meta_tool=False：
      计划工具直接暴露，始终可用。适合明确知道任务需要计划的场景。
    """

    # 计划变更钩子字典，key 为 hook_name，value 为同步或异步回调
    # 签名：(notebook: PlanNotebook, current_plan: Plan | None) -> None
    _plan_change_hooks: dict[
        str,
        Callable[["PlanNotebook", Plan], None]
        | Callable[["PlanNotebook", Plan], Awaitable[None]],
    ]
    """The hooks that will be triggered when the plan is changed. For example,
    used to display the plan on the frontend."""

    # description 是工具组的描述，当 enable_meta_tool=True 时，
    # LLM 通过读取这段描述来决定是否激活 plan_related 工具组
    description: str = (
        "The plan-related tools. Activate this tool when you need to execute "
        "complex task, e.g. building a website or a game. Once activated, "
        "you'll enter the plan mode, where you will be guided to complete "
        "the given query by creating and following a plan, and hint message "
        "wrapped by <system-hint></system-hint> will guide you to complete "
        "the task. If you think the user no longer wants to perform the "
        "current task, you need to confirm with the user and call the "
        "'finish_plan' function."
    )

    def __init__(
        self,
        max_subtasks: int | None = None,
        plan_to_hint: Callable[[Plan | None], str | None] | None = None,
        storage: PlanStorageBase | None = None,
    ) -> None:
        """Initialize the plan notebook.

        Args:
            max_subtasks (`int | None`, optional):
                The maximum number of subtasks in a plan.
                注意：当前版本 max_subtasks 存储于 self.max_tasks，
                但并未在 create_plan 中做实际的上限校验（预留字段）。
            plan_to_hint (`Callable[[Plan | None], str | None] | None`, \
             optional):
                The function to generate the hint message based on the
                current plan. If not provided, a default `DefaultPlanToHint`
                object will be used.
                替换示例：
                    def custom_hint(plan):
                        return f"<system-hint>进度：{plan.state}</system-hint>"
                    notebook = PlanNotebook(plan_to_hint=custom_hint)
            storage (`PlanStorageBase | None`, optional):
                The plan storage. If not provided, an in-memory storage will
                be used.
                替换示例（持久化场景）：
                    class RedisPlanStorage(PlanStorageBase): ...
                    notebook = PlanNotebook(storage=RedisPlanStorage())
        """
        super().__init__()

        self.max_tasks = max_subtasks
        # 若未提供自定义 hint 生成器，使用默认的 DefaultPlanToHint 实例
        self.plan_to_hint = plan_to_hint or DefaultPlanToHint()
        # 若未提供存储，默认使用内存存储（进程退出后历史计划丢失）
        self.storage = storage or InMemoryPlanStorage()

        # 当前活跃计划，同一时刻只有一个（None 表示无进行中计划）
        self.current_plan: Plan | None = None

        # 使用 OrderedDict 保证 hook 的触发顺序与注册顺序一致
        self._plan_change_hooks = OrderedDict()

        # 注册 current_plan 为可序列化状态字段
        # 这样 state_dict() 会把 current_plan 序列化到 JSON，
        # load_state_dict() 能从 JSON 恢复 current_plan（Pydantic 校验）
        self.register_state(
            "current_plan",
            custom_to_json=lambda _: _.model_dump() if _ else None,
            custom_from_json=lambda _: Plan.model_validate(_) if _ else None,
        )

    async def create_plan(
        self,
        name: str,
        description: str,
        expected_outcome: str,
        subtasks: list[SubTask],
    ) -> ToolResponse:
        """Create a plan by given name and sub-tasks.

        此方法作为工具函数暴露给 LLM，LLM 在判断任务足够复杂时主动调用。
        若当前已有进行中的计划，会直接替换（旧计划不归档到 storage）。
        如需先保留旧计划，应在调用前手动调用 finish_plan。

        Args:
            name (`str`):
                The plan name, should be concise, descriptive and not exceed
                10 words.
            description (`str`):
                The plan description, including the constraints, target and
                outcome to be achieved. The description should be clear,
                specific and concise, and all the constraints, target and
                outcome should be specific and measurable.
            expected_outcome (`str`):
                The expected outcome of the plan, which should be specific,
                concrete and measurable.
            subtasks (`list[SubTask]`):
                A list of sequential sub-tasks that make up the plan.
                子任务列表由 LLM 决定，通常包含 3-10 个步骤。

        Returns:
            `ToolResponse`:
                The response of the tool call.
        """
        plan = Plan(
            name=name,
            description=description,
            expected_outcome=expected_outcome,
            subtasks=subtasks,
        )

        if self.current_plan is None:
            res = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Plan '{name}' created successfully.",
                    ),
                ],
            )

        else:
            # 已有计划时直接替换，返回替换提示（不抛异常）
            res = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=(
                            "The current plan named "
                            f"'{self.current_plan.name}' is replaced by the "
                            f"newly created plan named '{name}'."
                        ),
                    ),
                ],
            )

        self.current_plan = plan
        # 每次计划/子任务状态改变后都会触发，通知外部观察者（如前端 UI）
        await self._trigger_plan_change_hooks()
        return res

    def _validate_current_plan(self) -> None:
        """Validate the current plan.

        内部校验方法，在所有需要操作 current_plan 的工具方法头部调用，
        防止 Agent 在未创建计划的情况下调用子任务操作。
        抛出 ValueError 而非返回 ToolResponse，因为这属于内部错误，
        不应该由 LLM 通过工具调用触发（LLM 应先调用 create_plan）。
        """
        if self.current_plan is None:
            raise ValueError(
                "The current plan is None, you need to create a plan by "
                "calling create_plan() first.",
            )

    async def revise_current_plan(
        self,
        subtask_idx: int,
        action: Literal["add", "revise", "delete"],
        subtask: SubTask | None = None,
    ) -> ToolResponse:
        """Revise the current plan by adding, revising or deleting a sub-task.

        计划修订工具，允许 LLM 在执行过程中动态调整计划。
        典型触发场景：
        - 发现某个子任务的描述不够准确
        - 执行中发现需要增加新步骤
        - 某个子任务无法完成，需要删除或替换
        - 用户临时变更了需求

        Args:
            subtask_idx (`int`):
                The index of the sub-task to be revised, starting from 0.
                对于 "add" 操作，新子任务会被插入到 subtask_idx 之前；
                对于 "revise"/"delete"，操作的是 subtask_idx 指向的子任务。
            action (`Literal["add", "revise", "delete"]`):
                The action to be performed on the sub-task. If "add", the
                sub-task will be inserted before the given index. If "revise",
                the sub-task at the given index will be revised. If "delete",
                the sub-task at the given index will be deleted.
            subtask (`SubTask | None`, optional):
                The sub-task to be added or revised. Required if action is
                "add" or "revise".

        Raises:
            `ValueError`:
                If the current plan is `None`, `ValueError` will be raised.

        Returns:
            `ToolResponse`:
                The response of the tool call.

        参数防御说明
        ------------
        revise_current_plan 对 LLM 输入做了多层防御：
        1. subtask_idx 若为字符串，尝试 int() 转换
        2. action 非法值 → 收集到 response list
        3. add/revise 缺少 subtask → 收集到 response list
        4. 越界校验（add 和非 add 有不同边界：add 允许等于 len，insert 到末尾）
        5. 统一返回 response[0]（只报第一个错误，简化 LLM 理解）
        """
        # Validate the arguments first
        response: list[str] = []
        if isinstance(subtask_idx, str):
            try:
                subtask_idx = int(subtask_idx)
            except ValueError:
                return ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text=f"Error: Invalid type for argument "
                            f"'subtask_idx'. Expected 'int', but got "
                            f"'{type(subtask_idx)}'.",
                        ),
                    ],
                )

        if action not in ["add", "revise", "delete"]:
            response.append(
                f"Invalid action '{action}'. Must be one of 'add', 'revise', "
                f"'delete'.",
            )

        if action in ["add", "revise"] and subtask is None:
            response.append(
                f"The subtask must be provided when action is '{action}', "
                "but got None.",
            )

        self._validate_current_plan()

        if action != "add" and subtask_idx >= len(
            self.current_plan.subtasks,
        ):
            response.append(
                f"Invalid subtask_idx '{subtask_idx}' for action "
                f"'{action}'. Must be between 0 "
                f"and {len(self.current_plan.subtasks) - 1}.",
            )

        # add 时允许 subtask_idx == len（插入到末尾），所以边界是 <=
        if action == "add" and not (
            0 <= subtask_idx <= len(self.current_plan.subtasks)
        ):
            max_idx = len(self.current_plan.subtasks)
            response.append(
                f"Invalid subtask_idx '{subtask_idx}' for action 'add'. "
                f"Must be between 0 and {max_idx}.",
            )

        if response:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text="Error: " + response[0],
                    ),
                ],
            )

        if subtask is not None:
            # Convert to SubTask model if it's a dict
            # LLM 传入的 subtask 可能是 dict，用 model_validate 转换并校验字段
            subtask = SubTask.model_validate(subtask)

        if action == "delete":
            subtask = self.current_plan.subtasks.pop(subtask_idx)
            await self._trigger_plan_change_hooks()
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Subtask (named '{subtask.name}') at index "
                        f"{subtask_idx} is deleted successfully.",
                    ),
                ],
            )

        if action == "add" and subtask:
            self.current_plan.subtasks.insert(subtask_idx, subtask)
            await self._trigger_plan_change_hooks()
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"New subtask is added successfully at index "
                        f"{subtask_idx}.",
                    ),
                ],
            )

        # revise：直接替换 subtask_idx 指向的子任务对象
        self.current_plan.subtasks[subtask_idx] = subtask
        await self._trigger_plan_change_hooks()
        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text=f"Subtask at index {subtask_idx} is revised "
                    f"successfully.",
                ),
            ],
        )

    async def update_subtask_state(
        self,
        subtask_idx: int,
        state: Literal["todo", "in_progress", "abandoned"],
    ) -> ToolResponse:
        """Update the state of a subtask by given index and state. Note if you
        want to mark a subtask as done, you SHOULD call `finish_subtask`
        instead with the specific outcome.

        状态更新工具，用于将子任务标记为 in_progress / todo / abandoned。
        注意：标记为 done 必须通过 finish_subtask（需提供具体产出），
        不允许通过本方法直接设置 done 状态（done 必须记录实际产出）。

        核心约束（update_subtask_state 是约束最多的工具）：
        1. 设为 in_progress 时，前序所有子任务必须已 done/abandoned
           （强制顺序执行，避免 Agent 跳跃执行）
        2. 设为 in_progress 时，不能已有其他子任务处于 in_progress
           （同一时刻只允许一个 in_progress）

        示例约束场景：
            子任务状态：[done, todo, todo]
            LLM 尝试：update_subtask_state(2, "in_progress")
            → 报错：Subtask at index 1 is not done yet

        Args:
            subtask_idx (`int`):
                The index of the subtask to be updated, starting from 0.
            state (`Literal["todo", "in_progress", "abandoned"]`):
                The new state of the subtask. If you want to mark a subtask
                as done, you SHOULD call `finish_subtask` instead with the
                specific outcome.
        """
        self._validate_current_plan()

        if isinstance(subtask_idx, str):
            try:
                subtask_idx = int(subtask_idx)
            except ValueError:
                pass

        if not isinstance(subtask_idx, int):
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Invalid type for argument 'subtask_idx'. "
                        f"Expected 'int', but got '{type(subtask_idx)}'.",
                    ),
                ],
            )

        if not 0 <= subtask_idx < len(self.current_plan.subtasks):
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Invalid subtask_idx '{subtask_idx}'. Must "
                        f"be between 0 and "
                        f"{len(self.current_plan.subtasks) - 1}.",
                    ),
                ],
            )

        if state not in ["todo", "in_progress", "abandoned"]:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Invalid state '{state}'. Must be one of "
                        "'todo', 'in_progress', 'abandoned'.",
                    ),
                ],
            )

        # Only one subtask can be in_progress at a time
        if state == "in_progress":
            # Check only one subtask is in_progress
            for idx, subtask in enumerate(self.current_plan.subtasks):
                # Check all previous subtasks are done or deprecated
                # 前序检查：idx < subtask_idx 的子任务必须全部 done/abandoned
                if idx < subtask_idx and subtask.state not in [
                    "done",
                    "abandoned",
                ]:
                    return ToolResponse(
                        content=[
                            TextBlock(
                                type="text",
                                text=(
                                    f"Subtask (at index {idx}) named "
                                    f"'{subtask.name}' is not done yet. You "
                                    "should finish the previous subtasks "
                                    "first."
                                ),
                            ),
                        ],
                    )

                # Check no other subtask is in_progress
                # 唯一性检查：全局不能已有其他 in_progress 子任务
                if subtask.state == "in_progress":
                    return ToolResponse(
                        content=[
                            TextBlock(
                                type="text",
                                text=(
                                    f"Subtask (at index {idx}) named "
                                    f"'{subtask.name}' is already "
                                    "'in_progress'. You should finish it "
                                    "first before starting another subtask."
                                ),
                            ),
                        ],
                    )

        self.current_plan.subtasks[subtask_idx].state = state

        # Update the plan state to in_progress if not already
        # refresh_plan_state() 根据子任务状态同步 Plan 本身的 state
        suffix = self.current_plan.refresh_plan_state()

        await self._trigger_plan_change_hooks()
        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text=f"Subtask at index {subtask_idx}, named "
                    f"'{self.current_plan.subtasks[subtask_idx].name}' "
                    f"is marked as '{state}' successfully. " + suffix,
                ),
            ],
        )

    async def finish_subtask(
        self,
        subtask_idx: int,
        subtask_outcome: str,
    ) -> ToolResponse:
        """Label the subtask as done by given index and outcome.

        完成子任务的专用工具（区别于 update_subtask_state）。
        必须提供具体的产出内容（subtask_outcome），用于记录实际执行结果。
        完成后自动激活下一个子任务（设为 in_progress），减少 Agent 调用次数。

        subtask_outcome 的质量要求
        --------------------------
        不应该是行为描述（"我已经写了代码"），应该是具体可验证的结果：
        - 好的产出：
          "文件已创建：/workspace/index.html，包含 HTML 骨架"
          "搜索结果：共 5 篇文章，标题分别为：xxx, yyy, zzz"
        - 差的产出：
          "I have searched xxx"
          "I have written the code for xxx"

        自动推进机制
        ------------
        finish_subtask 完成后若还有下一个子任务，会自动将其设为 in_progress：
            [done, in_progress, todo] → finish_subtask(1) → [done, done, in_progress]
        这减少了 Agent 单独调用 update_subtask_state 的步骤。

        Args:
            subtask_idx (`int`):
                The index of the sub-task to be marked as done, starting
                from 0.
            subtask_outcome (`str`):
                The specific outcome of the sub-task, should exactly match the
                expected outcome in the sub-task description. SHOULDN't be
                what you did or general description, e.g. "I have searched
                xxx", "I have written the code for xxx", etc. It SHOULD be
                the specific data, information, or path to the file, e.g.
                "There are 5 articles about xxx, they are\\n- xxx\\n- xxx\\n..."
        """
        self._validate_current_plan()

        if isinstance(subtask_idx, str):
            try:
                subtask_idx = int(subtask_idx)
            except ValueError:
                pass

        if not isinstance(subtask_idx, int):
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Invalid type for argument 'subtask_idx'. "
                        f"Expected 'int', but got '{type(subtask_idx)}'.",
                    ),
                ],
            )

        if not 0 <= subtask_idx < len(self.current_plan.subtasks):
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Invalid subtask_idx '{subtask_idx}'. Must "
                        f"be between 0 and "
                        f"{len(self.current_plan.subtasks) - 1}.",
                    ),
                ],
            )

        # 同样做前序检查，防止跳跃完成（与 update_subtask_state 一致）
        for idx, subtask in enumerate(
            self.current_plan.subtasks[0:subtask_idx],
        ):
            if subtask.state not in ["done", "abandoned"]:
                return ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text=(
                                "Cannot finish subtask at index "
                                f"{subtask_idx} because the previous "
                                f"subtask (at index {idx}) named "
                                f"'{subtask.name}' is not done yet. You "
                                "should finish the previous subtasks first."
                            ),
                        ),
                    ],
                )

        # Label the subtask as done
        # subtask.finish() 会同时设置 state="done", outcome, finished_at
        self.current_plan.subtasks[subtask_idx].finish(subtask_outcome)
        # Auto activate the next subtask if exists
        # 自动激活机制：下一个子任务立即变为 in_progress，减少 Agent 一次调用
        if subtask_idx + 1 < len(self.current_plan.subtasks):
            self.current_plan.subtasks[subtask_idx + 1].state = "in_progress"
            next_subtask = self.current_plan.subtasks[subtask_idx + 1]
            await self._trigger_plan_change_hooks()
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=(
                            f"Subtask (at index {subtask_idx}) named "
                            f"'{self.current_plan.subtasks[subtask_idx].name}'"
                            " is marked as done successfully. The next "
                            f"subtask named '{next_subtask.name}' is "
                            f"activated."
                        ),
                    ),
                ],
            )

        # 已是最后一个子任务，完成后没有自动激活，等待 Agent 调用 finish_plan
        await self._trigger_plan_change_hooks()
        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text=(
                        f"Subtask (at index {subtask_idx}) named "
                        f"'{self.current_plan.subtasks[subtask_idx].name}'"
                        " is marked as done successfully. "
                    ),
                ),
            ],
        )

    async def view_subtasks(self, subtask_idx: list[int]) -> ToolResponse:
        """View the details of the sub-tasks by given indexes.

        查看子任务详情工具，当 Agent 需要了解子任务的完整信息
        （描述、预期产出、创建时间等）时使用。
        支持批量查看（传入多个索引），越界索引会单独报错而不影响其他有效索引。

        Args:
            subtask_idx (`list[int]`):
                The indexes of the sub-tasks to be viewed, starting from 0.
        """
        self._validate_current_plan()

        gathered_strs = []
        invalid_subtask_idx = []
        for idx in subtask_idx:
            if not 0 <= idx < len(self.current_plan.subtasks):
                invalid_subtask_idx.append(idx)
                continue

            # to_markdown(detailed=True) 输出：状态 + 名称 + 描述 + 预期产出 + 创建时间
            # 已完成的子任务还会显示 finished_at 和实际 outcome
            subtask_markdown = self.current_plan.subtasks[idx].to_markdown(
                detailed=True,
            )
            gathered_strs.append(
                f"Subtask at index {idx}:\n"
                "```\n"
                f"{subtask_markdown}\n"
                "```\n",
            )

        if invalid_subtask_idx:
            gathered_strs.append(
                f"Invalid subtask_idx '{invalid_subtask_idx}'. Must be "
                f"between 0 and {len(self.current_plan.subtasks) - 1}.",
            )

        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text="\n".join(gathered_strs),
                ),
            ],
        )

    async def finish_plan(
        self,
        state: Literal["done", "abandoned"],
        outcome: str,
    ) -> ToolResponse:
        """Finish the current plan by given outcome, or abandon it with the
        given reason if the user no longer wants to perform it. Note that you
        SHOULD confirm with the user before abandoning the plan.

        计划终结工具，将当前计划标记为完成或放弃，并归档到 storage。
        调用后 current_plan 置 None，PlanNotebook 回到无计划状态。

        两种结束模式：
        - state="done"：正常完成，outcome 是最终产出的汇总
        - state="abandoned"：提前放弃，outcome 是放弃原因
          注意：abandoned 前应向用户确认，避免误操作

        生命周期链接
        ------------
        finish_plan 是 current_plan → storage 的唯一通道：
            current_plan.finish(state, outcome)  # 设置状态/产出/完成时间
            storage.add_plan(current_plan)       # 写入历史
            current_plan = None                  # 清空当前计划

        历史计划可通过 view_historical_plans / recover_historical_plan 访问。

        Args:
            state (`Literal["done", "abandoned"]`):
                The state to finish the plan. If "done", the plan will be
                marked as done with the given outcome. If "abandoned", the
                plan will be abandoned with the given reason.
            outcome (`str`):
                The specific outcome of the plan if state is "done", or the
                reason for abandoning the plan if state is "abandoned".
        """
        if self.current_plan is None:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text="There is no plan to finish.",
                    ),
                ],
            )

        self.current_plan.finish(state, outcome)

        # Store the finished plan into history
        await self.storage.add_plan(self.current_plan)

        self.current_plan = None
        await self._trigger_plan_change_hooks()
        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text=f"The current plan is finished successfully as "
                    f"'{state}'.",
                ),
            ],
        )

    async def view_historical_plans(self) -> ToolResponse:
        """View the historical plans.

        查看历史已完成/放弃的计划列表（不含当前进行中的计划）。
        只返回摘要信息（ID、名称、创建时间、描述、状态），
        不含子任务详情（避免 Token 过多）。
        若需恢复某个历史计划，可通过 recover_historical_plan(plan_id) 实现。
        """
        historical_plans = await self.storage.get_plans()

        plans_str = [
            f"""Plan named '{_.name}':
- ID: {_.id}
- Created at: {_.created_at}
- Description: {_.description}
- State: {_.state}
"""
            for _ in historical_plans
        ]

        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text="\n".join(plans_str),
                ),
            ],
        )

    async def recover_historical_plan(self, plan_id: str) -> ToolResponse:
        """Recover a historical plan by given plan ID, the plan ID can be
        obtained by calling `view_historical_plans`. Note the recover
        operation will override the current plan if exists.

        恢复历史计划工具，将一个已完成/放弃的历史计划恢复为当前活跃计划。
        典型使用场景：
        - 用户说"我想继续之前那个计划"
        - 任务中断后重新开始
        - 不同对话 session 间恢复工作进度

        恢复时的当前计划处理
        --------------------
        如果当前已有进行中的计划：
        1. 若 current_plan 尚未完成（state != "done"），自动标记为 "abandoned"
        2. 将 current_plan 归档到 storage（避免数据丢失）
        3. 将 historical_plan 设为新的 current_plan

        Args:
            plan_id (`str`):
                The ID of the historical plan to be recovered.
                plan_id 来自 view_historical_plans() 返回的结果。
        """
        historical_plan = await self.storage.get_plan(plan_id)
        if historical_plan is None:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Cannot find the plan with ID '{plan_id}'.",
                    ),
                ],
            )

        # Store the current plan into history if exists
        if self.current_plan:
            # 当前计划未完成时，自动标记为 abandoned（被新计划中断）
            if self.current_plan.state != "done":
                self.current_plan.finish(
                    "abandoned",
                    f"The plan execution is interrupted by a new plan "
                    f"with ID '{historical_plan.id}'.",
                )
            # 先归档当前计划，再切换（保证历史记录完整性）
            await self.storage.add_plan(self.current_plan)
            res = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=(
                            "The current plan named "
                            f"'{self.current_plan.name}' is replaced by the "
                            f"historical plan named '{historical_plan.name}' "
                            f"with ID '{historical_plan.id}'."
                        ),
                    ),
                ],
            )
        else:
            res = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=(
                            f"Historical plan named '{historical_plan.name}' "
                            f"with ID '{historical_plan.id}' is recovered "
                            "successfully."
                        ),
                    ),
                ],
            )
        self.current_plan = historical_plan
        await self._trigger_plan_change_hooks()
        return res

    def list_tools(
        self,
    ) -> list[Callable[..., Coroutine[Any, Any, ToolResponse]]]:
        """List all tool functions provided to agent

        向 ReActAgent 暴露全部 8 个工具函数的入口。
        ReActAgent 在 __init__ 时调用此方法，将这些函数逐个注册到 Toolkit：
            for tool in plan_notebook.list_tools():
                toolkit.register_tool_function(tool, group_name="plan_related")

        工具函数分三组：
        - 子任务管理（粒度最细，操作频率最高）：
          view_subtasks / update_subtask_state / finish_subtask
        - 计划管理（整体操作）：
          create_plan / revise_current_plan / finish_plan
        - 历史管理（跨 session 恢复）：
          view_historical_plans / recover_historical_plan

        Returns:
            `list[Callable[..., ToolResponse]]`:
                A list of all tool functions provided by the plan notebook to
                the agent.
        """
        return [
            # subtask related tools
            self.view_subtasks,
            self.update_subtask_state,
            self.finish_subtask,
            # plan related tools
            self.create_plan,
            self.revise_current_plan,
            self.finish_plan,
            # historical plan related tools
            self.view_historical_plans,
            self.recover_historical_plan,
        ]

    async def get_current_hint(self) -> Msg | None:
        """Get the hint message based on the current plan and subtasks states.
        This function will call the `plan_to_hint` function to generate the
        hint message.

        由 ReActAgent._reasoning() 在每次推理前调用（非 Agent 直接调用）。
        生成的 Msg 以 role="user" 包装，注入 memory 后 LLM 在上下文中能看到它。
        Msg 带有 marks=HINT 标记，记忆压缩时会自动清理，不污染长期上下文。

        调用链：
            ReActAgent._reasoning()
              → plan_notebook.get_current_hint()
                  → self.plan_to_hint(self.current_plan)  # DefaultPlanToHint.__call__
                      → 根据子任务状态选模板 → 返回 hint_str
              → memory.add(hint_msg, marks=HINT)
              → LLM 推理时看到 hint，做出正确决策

        Returns:
            `Msg | None`:
                The hint message wrapped by <system-hint></system-hint>, or
                None if there is no relevant hint.
                返回 None 时 memory.add(None) 不会添加任何消息，安全。
        """
        hint_content = self.plan_to_hint(self.current_plan)
        if hint_content:
            # 以 role="user" 包装：LLM 能从对话历史中看到这条 hint
            # name="user" 与 role="user" 保持一致
            msg = Msg(
                "user",
                hint_content,
                "user",
            )
            return msg

        return None

    def register_plan_change_hook(
        self,
        hook_name: str,
        hook: Callable[["PlanNotebook", Plan], None]
        | Callable[["PlanNotebook", Plan], Awaitable[None]],
    ) -> None:
        """Register a plan hook that will be triggered when the plan is
        changed.

        注册计划变更回调，在任意工具函数修改 current_plan 后自动触发。
        支持同步和异步两种 hook 函数，内部通过 _execute_async_or_sync_func 统一处理。

        触发时机（所有修改 current_plan 的方法末尾均会调用）：
        - create_plan / revise_current_plan
        - update_subtask_state / finish_subtask
        - finish_plan / recover_historical_plan

        典型用途：
        1. 前端 UI 实时刷新计划看板
        2. 持久化当前计划状态到外部存储
        3. 发送通知/日志

        示例：
            .. code-block:: python

                async def refresh_frontend(notebook, plan):
                    await websocket.send_json(
                        plan.to_markdown() if plan else "No active plan"
                    )

                notebook.register_plan_change_hook("ws_refresh", refresh_frontend)

        Args:
            hook_name (`str`):
                The name of the hook, should be unique.
                同名 hook 会被覆盖（OrderedDict 行为）。
            hook (`Callable[["PlanNotebook", Plan], None] | \
            Callable[["PlanNotebook", Plan], Awaitable[None]]):
                The hook function, which takes the current plan as input and
                returns nothing.
                注意：hook 传入的是 current_plan（可能为 None，如 finish_plan 后）。
        """
        self._plan_change_hooks[hook_name] = hook

    def remove_plan_change_hook(self, hook_name: str) -> None:
        """Remove a plan change hook by given name.

        移除指定名称的计划变更 hook。
        若 hook_name 不存在，抛出 ValueError（而非静默忽略）。

        Args:
            hook_name (`str`):
                The name of the hook to be removed.
        """
        if hook_name in self._plan_change_hooks:
            self._plan_change_hooks.pop(hook_name)
        else:
            raise ValueError(f"Hook '{hook_name}' not found.")

    async def _trigger_plan_change_hooks(self) -> None:
        """Trigger all the plan change hooks.

        遍历所有已注册的 hook，按注册顺序依次触发。
        使用 _execute_async_or_sync_func 自动适配同步/异步 hook：
        - 同步函数：直接调用
        - 异步函数：await 调用
        传入参数：(self, self.current_plan) — hook 可访问整个 PlanNotebook
        以及当前计划（finish_plan 后为 None）。
        """
        for hook in self._plan_change_hooks.values():
            await _execute_async_or_sync_func(
                hook,
                self,
                self.current_plan,
            )
