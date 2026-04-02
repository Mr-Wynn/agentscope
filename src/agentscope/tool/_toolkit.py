# -*- coding: utf-8 -*-
"""The toolkit class for tool calls in agentscope.

该模块提供了 AgentScope 中工具调用（Tool Call）的核心管理类 Toolkit。

核心能力概览：
1. **工具函数（Tool Functions）管理**
   - 支持注册普通函数、异步函数、流式函数（Generator/AsyncGenerator）；
   - 从函数 docstring 中自动解析 JSON Schema，暴露给 LLM；
   - 支持分组（Group）管理，组可按需激活/停用，节省 LLM 上下文；
   - 支持 preset_kwargs（预置参数，不暴露给 LLM）；
   - 支持 Pydantic BaseModel 动态扩展 JSON Schema；
   - 支持同名冲突策略：raise / override / skip / rename；
   - 支持 postprocess_func 对工具结果进行后处理；
   - 支持 async_execution 模式（实验性，后台异步执行并返回 task_id）。

2. **MCP 客户端（MCP Clients）集成**
   - 直接从 MCP 客户端注册其提供的工具函数；
   - 支持按客户端名称批量移除工具函数。

3. **Agent Skill（智能体技能）管理**
   - 从指定目录加载技能（需含 SKILL.md 与 YAML Front Matter）；
   - 自动生成技能提示词，可附加到系统 prompt 中。

4. **中间件（Middleware）机制**
   - 洋葱模型中间件，可在工具执行前后注入自定义逻辑（鉴权、日志、修改结果等）。

5. **状态序列化（State Dict）**
   - 继承自 StateModule，支持 state_dict() / load_state_dict()，
     用于保存/恢复各工具组的激活状态。

使用示例（Usage Example）：

    import asyncio
    from agentscope.tool import Toolkit
    from agentscope.tool._response import ToolResponse
    from agentscope.message import TextBlock, ToolUseBlock

    # --- 1. 注册普通工具函数 ---
    def add(a: int, b: int) -> ToolResponse:
        \"\"\"Add two numbers.

        Args:
            a (int): First number.
            b (int): Second number.

        Returns:
            ToolResponse: The sum.
        \"\"\"
        return ToolResponse(content=[TextBlock(type="text", text=str(a + b))])

    toolkit = Toolkit()
    toolkit.register_tool_function(add)

    # 获取 JSON Schema（暴露给 LLM）
    schemas = toolkit.get_json_schemas()

    # --- 2. 工具分组管理 ---
    toolkit.create_tool_group("search", "Search related tools", active=False)
    toolkit.register_tool_function(add, group_name="search")
    toolkit.update_tool_groups(["search"], active=True)

    # --- 3. 执行工具调用 ---
    async def main():
        tool_call = ToolUseBlock(
            type="tool_use", id="1", name="add", input={"a": 1, "b": 2}
        )
        async for response in toolkit.call_tool_function(tool_call):
            print(response)  # ToolResponse with "3"

    asyncio.run(main())

    # --- 4. 中间件注册 ---
    async def logging_middleware(kwargs, next_handler):
        print(f"Before: {kwargs['tool_call']['name']}")
        async for resp in await next_handler(**kwargs):
            yield resp
        print(f"After: {kwargs['tool_call']['name']}")

    toolkit.register_middleware(logging_middleware)

    # --- 5. Agent Skill 注册 ---
    # toolkit.register_agent_skill("/path/to/skill_dir")
    # prompt = toolkit.get_agent_skill_prompt()

TODO: We should consider to split this `Toolkit` class in the future.
"""
# pylint: disable=too-many-lines
import asyncio
import inspect
import os
from copy import deepcopy
from functools import partial, wraps
from typing import (
    AsyncGenerator,
    Literal,
    Any,
    Type,
    Generator,
    Callable,
    Awaitable,
    Coroutine,
)

import mcp
import shortuuid
from pydantic import (
    BaseModel,
    Field,
    create_model,
)

from ._async_wrapper import (
    _async_generator_wrapper,
    _object_wrapper,
    _sync_generator_wrapper,
)
from ._response import ToolResponse
from ._types import ToolGroup, AgentSkill, RegisteredToolFunction
from .._utils._common import _parse_tool_function
from ..mcp import (
    MCPToolFunction,
    MCPClientBase,
    StatefulClientBase,
)
from ..message import (
    ToolUseBlock,
    TextBlock,
)
from ..module import StateModule
from ..types import (
    JSONSerializableObject,
    ToolFunction,
)
from ..tracing._trace import trace_toolkit
from .._logging import logger


def _apply_middlewares(
    func: Callable[
        ...,
        Coroutine[Any, Any, AsyncGenerator[ToolResponse, None]],
    ],
) -> Callable[..., AsyncGenerator[ToolResponse, None]]:
    """在运行时动态应用已注册中间件链的装饰器。

    该装饰器作用于 Toolkit.call_tool_function()，实现洋葱模型：
    - 从 Toolkit._middlewares 列表中读取中间件；
    - 以逆序将中间件逐层包裹，构建调用链；
    - 最内层为原始 call_tool_function 逻辑，最外层为最后注册的中间件。

    执行顺序（以两个中间件 mw1、mw2 为例）：
        mw1 → mw2 → 原始函数 → mw2 → mw1

    .. note:: 中间件必须是异步生成器函数（async generator），yield `ToolResponse`。
    """

    @wraps(func)
    async def wrapper(
        self: "Toolkit",
        tool_call: ToolUseBlock,
    ) -> AsyncGenerator[ToolResponse, None]:
        """应用中间件链后执行工具函数的包装器。"""
        middlewares = getattr(self, "_middlewares", [])

        if not middlewares:
            # 无中间件，直接调用原始函数
            async for chunk in await func(self, tool_call):
                yield chunk
            return

        # 构建中间件链：从最内层（base_handler）开始，逆序包裹每个中间件
        async def base_handler(
            **kwargs: Any,
        ) -> AsyncGenerator[ToolResponse, None]:
            """最内层处理器：调用原始 call_tool_function 逻辑。"""
            return await func(self, **kwargs)

        # 逆序遍历，使第一个注册的中间件位于最外层
        current_handler = base_handler
        for middleware in reversed(middlewares):

            def make_handler(mw: Callable, handler: Callable) -> Callable:
                """工厂函数：为每个中间件创建独立的闭包处理器，避免循环引用问题。"""

                async def wrapped(
                    **kwargs: Any,
                ) -> AsyncGenerator[ToolResponse, None]:
                    """将中间件与下一层处理器组合的包装器。"""
                    return mw(kwargs, handler)

                return wrapped

            current_handler = make_handler(middleware, current_handler)

        # 执行最外层中间件（即整条链）
        async for chunk in await current_handler(tool_call=tool_call):
            yield chunk

    return wrapper


class Toolkit(StateModule):  # pylint: disable=too-many-public-methods
    """AgentScope 中工具调用的核心管理类。

    Toolkit 负责注册、管理和执行工具函数（Tool Functions）、MCP 客户端工具、
    以及 Agent Skill（智能体技能）。它是 AgentScope Agent 与外部工具能力之间的
    统一接口层。

    **关于工具函数（Tool Functions）：**

    - 自动从 docstring 解析 JSON Schema，供 LLM 理解函数用途和参数；
    - 支持按 Group（工具组）管理，可按需激活/停用，节省 LLM 上下文窗口；
    - 支持通过 Pydantic BaseModel 动态扩展 JSON Schema；
    - 提供统一的流式执行接口（AsyncGenerator），同时兼容非流式函数。

    **关于 MCP 客户端（MCP Clients）：**

    - 直接从 MCP 客户端注册其暴露的工具函数；
    - 支持按客户端名称批量移除已注册的工具函数。

    **关于 Agent Skill（智能体技能）：**

    - 从指定目录扫描并注册技能（目录需含 SKILL.md 及 YAML Front Matter）；
    - 自动生成技能说明 prompt，供 Agent 的系统提示词使用。

    **核心属性：**
        tools: 已注册工具函数的字典，key 为函数名。
        groups: 工具组字典，key 为组名，value 为 ToolGroup 对象。
        skills: 已注册 Agent Skill 的字典，key 为技能名。
    """

    _DEFAULT_AGENT_SKILL_INSTRUCTION = (
        "# Agent Skills\n"
        "The agent skills are a collection of folds of instructions, scripts, "
        "and resources that you can load dynamically to improve performance "
        "on specialized tasks. Each agent skill has a `SKILL.md` file in its "
        "folder that describes how to use the skill. If you want to use a "
        "skill, you MUST read its `SKILL.md` file carefully."
    )

    _DEFAULT_AGENT_SKILL_TEMPLATE = """## {name}
{description}
Check "{dir}/SKILL.md" for how to use this skill"""

    def __init__(
        self,
        agent_skill_instruction: str | None = None,
        agent_skill_template: str | None = None,
    ) -> None:
        """初始化 Toolkit。

        Args:
            agent_skill_instruction (`str | None`, optional):
                在系统提示词中介绍 Agent Skill 整体的说明文字。若不提供，
                使用默认说明（_DEFAULT_AGENT_SKILL_INSTRUCTION）。
            agent_skill_template (`str | None`, optional):
                单个 Agent Skill 的展示模板，需包含 `{name}`、`{description}`、
                `{dir}` 三个占位符。若不提供，使用默认模板
                （_DEFAULT_AGENT_SKILL_TEMPLATE）。
        """
        super().__init__()

        # 已注册工具函数字典，key 为函数名，value 为 RegisteredToolFunction 对象
        self.tools: dict[str, RegisteredToolFunction] = {}
        # 工具组字典，key 为组名，value 为 ToolGroup 对象
        # "basic" 组默认始终激活，无需在此显式创建
        self.groups: dict[str, ToolGroup] = {}
        # 已注册 Agent Skill 字典，key 为技能名
        self.skills: dict[str, AgentSkill] = {}
        # 已注册中间件列表，按注册顺序存储，执行时逆序包裹
        self._middlewares: list = []

        # Agent Skill 提示词的总体说明
        self._agent_skill_instruction = (
            agent_skill_instruction or self._DEFAULT_AGENT_SKILL_INSTRUCTION
        )
        # 单个 Agent Skill 的提示词模板
        self._agent_skill_template = (
            agent_skill_template or self._DEFAULT_AGENT_SKILL_TEMPLATE
        )

        # 实验性功能：异步工具执行的任务管理
        # _async_tasks: 正在后台执行的 asyncio.Task，key 为 task_id
        # _async_results: 已完成的异步任务结果，key 为 task_id
        self._async_tasks: dict[str, asyncio.Task] = {}
        self._async_results: dict[str, ToolResponse] = {}

    def create_tool_group(
        self,
        group_name: str,
        description: str,
        active: bool = False,
        notes: str | None = None,
    ) -> None:
        """创建一个工具组，用于对工具函数进行分组管理。

        工具组机制设计思路：
        - "basic" 组是内置的默认组，始终处于激活状态，所有工具函数默认归属其中；
        - 自定义组初始默认为停用（active=False），可按需激活；
        - 只有激活组中的工具函数才会出现在 get_json_schemas() 的返回结果中，
          从而控制暴露给 LLM 的工具列表，节省上下文窗口。

        Args:
            group_name (`str`):
                工具组名称，不能与已有组名或 "basic" 重复。
            description (`str`):
                工具组描述，用于向 LLM 说明该组工具的用途。
            active (`bool`, defaults to `False`):
                初始激活状态。True 表示该组工具立即对 LLM 可见。
            notes (`str | None`, optional):
                该组的使用注意事项，激活时可通过 get_activated_notes() 获取，
                附加到系统提示词中提示 Agent 如何正确使用这些工具。

        Raises:
            ValueError: 若 group_name 已存在或为 "basic"。

        Example::

            toolkit = Toolkit()
            toolkit.create_tool_group(
                "search",
                "Search related tools for web and database queries",
                active=False,
                notes="Always verify search results before using them.",
            )
        """
        if group_name in self.groups or group_name == "basic":
            raise ValueError(
                f"Tool group '{group_name}' is already registered in the "
                "toolkit.",
            )

        self.groups[group_name] = ToolGroup(
            name=group_name,
            description=description,
            notes=notes,
            active=active,
        )

    def update_tool_groups(self, group_names: list[str], active: bool) -> None:
        """批量更新指定工具组的激活状态。

        激活的组中的工具函数将出现在 get_json_schemas() 的返回结果中；
        停用的组中的工具函数将被隐藏，LLM 无法感知和调用。

        .. note:: "basic" 组始终激活，传入 "basic" 时会记录警告并跳过。

        Args:
            group_names (`list[str]`):
                要更新的工具组名称列表。
            active (`bool`):
                True 表示激活，False 表示停用。

        Example::

            # 激活 "search" 和 "code" 两个工具组
            toolkit.update_tool_groups(["search", "code"], active=True)

            # 停用所有自定义工具组
            toolkit.update_tool_groups(list(toolkit.groups.keys()), active=False)
        """

        for group_name in group_names:
            if group_name == "basic":
                logger.warning(
                    "The 'basic' tool group is always active, skipping it.",
                )

            if group_name in self.groups:
                self.groups[group_name].active = active

    def remove_tool_groups(self, group_names: str | list[str]) -> None:
        """移除指定工具组及其下所有工具函数。

        删除工具组时，该组内注册的所有工具函数也会一并从 self.tools 中删除。
        "basic" 组不可删除。

        Args:
            group_names (`str | list[str]`):
                要删除的工具组名称，可以是单个字符串或字符串列表。

        Raises:
            TypeError: 若 group_names 不是字符串或字符串列表。
            ValueError: 若尝试删除 "basic" 组。

        Example::

            # 删除 "search" 工具组及其所有工具函数
            toolkit.remove_tool_groups("search")

            # 批量删除多个工具组
            toolkit.remove_tool_groups(["search", "code"])
        """
        if isinstance(group_names, str):
            group_names = [group_names]

        if not isinstance(group_names, list) or not all(
            isinstance(_, str) for _ in group_names
        ):
            raise TypeError(
                f"The group_names must be a list of strings, "
                f"but got {type(group_names)}.",
            )

        if "basic" in group_names:
            raise ValueError(
                "Cannot remove the default 'basic' tool group.",
            )

        for group_name in group_names:
            self.groups.pop(group_name, None)

        # 同步删除属于这些组的工具函数
        tool_names = deepcopy(list(self.tools.keys()))
        for tool_name in tool_names:
            if self.tools[tool_name].group in group_names:
                self.tools.pop(tool_name)

    # pylint: disable=too-many-branches, too-many-statements
    def register_tool_function(
        self,
        tool_func: ToolFunction,
        group_name: str | Literal["basic"] = "basic",
        preset_kwargs: dict[str, JSONSerializableObject] | None = None,
        func_name: str | None = None,
        func_description: str | None = None,
        json_schema: dict | None = None,
        include_long_description: bool = True,
        include_var_positional: bool = False,
        include_var_keyword: bool = False,
        postprocess_func: (
            Callable[
                [ToolUseBlock, ToolResponse],
                ToolResponse | None,
            ]
            | Callable[
                [ToolUseBlock, ToolResponse],
                Awaitable[ToolResponse | None],
            ]
        )
        | None = None,
        namesake_strategy: Literal[
            "override",
            "skip",
            "raise",
            "rename",
        ] = "raise",
        async_execution: bool = False,
    ) -> None:
        """向 Toolkit 注册一个工具函数，使其可被 LLM 感知和调用。

        注册流程：
        1. 校验 group_name 是否存在；
        2. 根据函数类型（MCPToolFunction / partial / 普通函数）提取函数名、
           原始函数对象和 JSON Schema；
        3. 若提供了自定义 func_name / func_description，覆盖 schema 中的对应字段；
        4. 从 JSON Schema 中移除 preset_kwargs 中的参数，避免暴露给 LLM；
        5. 按 namesake_strategy 处理同名冲突；
        6. 构建 RegisteredToolFunction 对象，写入 self.tools。

        Args:
            tool_func (`ToolFunction`):
                工具函数，支持：同步函数、异步函数、同步/异步生成器函数
                （流式返回），但返回值必须是 ToolResponse 对象或其生成器。
            group_name (`str | Literal["basic"]`, defaults to `"basic"`):
                工具所属分组。"basic" 组始终对 LLM 可见；自定义组只有激活时
                才对 LLM 可见。
            preset_kwargs (`dict[str, JSONSerializableObject] | None`, optional):
                预置参数，由框架/开发者固定传入，不暴露给 LLM，也不出现在
                JSON Schema 中。适合传入 API Key、数据库连接等固定参数。
            func_name (`str | None`, optional):
                自定义函数名称（覆盖函数的 __name__）。若提供，需与
                func_description 和 json_schema 中的名称保持一致。
            func_description (`str | None`, optional):
                自定义函数描述（覆盖从 docstring 自动提取的描述）。
            json_schema (`dict | None`, optional):
                手动提供的完整 JSON Schema，格式为::

                    {
                        "type": "function",
                        "function": {
                            "name": "xxx",
                            "description": "xxx",
                            "parameters": {...}
                        }
                    }

                若提供，将跳过自动从 docstring 解析的过程。
            include_long_description (`bool`, defaults to `True`):
                自动解析 docstring 时，是否包含长描述（除第一行外的详细说明）。
            include_var_positional (`bool`, defaults to `False`):
                是否将 *args 参数包含到 JSON Schema 中。
            include_var_keyword (`bool`, defaults to `False`):
                是否将 **kwargs 参数包含到 JSON Schema 中。
            postprocess_func (`Callable | None`, optional):
                工具执行完成后调用的后处理函数，接收 (ToolUseBlock, ToolResponse)
                两个参数。若返回 None，使用原始结果；若返回 ToolResponse，
                使用返回值替代原始结果。支持同步和异步两种形式。
            namesake_strategy (`Literal['raise', 'override', 'skip', 'rename']`,
            defaults to `'raise'`):
                同名冲突处理策略：

                - ``'raise'``（默认）：抛出 ValueError；
                - ``'override'``：用新函数覆盖已有同名函数；
                - ``'skip'``：跳过注册，保留已有函数；
                - ``'rename'``：自动为新函数追加随机后缀以避免冲突。
            async_execution (`bool`, defaults to `False`):
                **实验性功能**。若为 True，工具函数将在后台异步执行，
                立即返回 task_id，Agent 可通过 view_task / wait_task /
                cancel_task 查询或取消任务。

        Raises:
            ValueError: group_name 不存在，或同名冲突且策略为 'raise'。
            AssertionError: 手动提供的 json_schema 格式不合法。

        Example::

            # 注册普通工具函数（自动从 docstring 解析 JSON Schema）
            def search(query: str) -> ToolResponse:
                \"\"\"Search the web.

                Args:
                    query (str): The search query.
                \"\"\"
                ...

            toolkit.register_tool_function(search)

            # 预置参数（api_key 不暴露给 LLM）
            from functools import partial
            toolkit.register_tool_function(
                partial(search, api_key="secret"),
                preset_kwargs={"api_key": "secret"},
            )

            # 注册到自定义分组，并指定同名策略
            toolkit.register_tool_function(
                search,
                group_name="search_group",
                namesake_strategy="override",
            )
        """
        # 校验 group_name 是否已创建（"basic" 为内置默认组，无需创建）
        if group_name not in self.groups and group_name != "basic":
            raise ValueError(
                f"Tool group '{group_name}' not found.",
            )

        # 若手动提供了 JSON Schema，校验其格式合法性
        if json_schema:
            assert (
                isinstance(json_schema, dict)
                and "type" in json_schema
                and json_schema["type"] == "function"
                and "function" in json_schema
                and isinstance(json_schema["function"], dict)
            ), "Invalid JSON schema for the tool function."

        # 根据函数类型分别处理：MCPToolFunction / partial / 普通函数
        mcp_name = None
        if isinstance(tool_func, MCPToolFunction):
            # MCP 工具函数：直接使用其内置的名称和 JSON Schema
            input_func_name = tool_func.name
            original_func = tool_func.__call__
            json_schema = json_schema or tool_func.json_schema
            mcp_name = tool_func.mcp_name

        elif isinstance(tool_func, partial):
            # partial 函数：提取原始函数，将 args 转为 kwargs，合并到 preset_kwargs
            kwargs = tool_func.keywords
            # 将位置参数转换为关键字参数（按参数顺序映射）
            if tool_func.args:
                param_names = list(
                    inspect.signature(tool_func.func).parameters.keys(),
                )
                for i, arg in enumerate(tool_func.args):
                    if i < len(param_names):
                        kwargs[param_names[i]] = arg

            preset_kwargs = {
                **kwargs,
                **(preset_kwargs or {}),
            }

            input_func_name = tool_func.func.__name__
            original_func = tool_func.func
            # 从原始函数的 docstring 解析 JSON Schema
            json_schema = json_schema or _parse_tool_function(
                tool_func.func,
                include_long_description=include_long_description,
                include_var_positional=include_var_positional,
                include_var_keyword=include_var_keyword,
            )

        else:
            # 普通函数（同步/异步/生成器）
            input_func_name = tool_func.__name__
            original_func = tool_func
            # 从函数 docstring 自动解析 JSON Schema
            json_schema = json_schema or _parse_tool_function(
                tool_func,
                include_long_description=include_long_description,
                include_var_positional=include_var_positional,
                include_var_keyword=include_var_keyword,
            )

        # 若提供了自定义函数名，记录原始名称（用于后续追踪）
        original_name = input_func_name if func_name else None

        # 确定最终使用的函数名（自定义名 > 函数原名）
        func_name = func_name or input_func_name

        # 将函数名写入 JSON Schema（确保 schema 与注册名一致）
        json_schema["function"]["name"] = func_name

        # 若提供了自定义描述，覆盖 schema 中的描述
        if func_description:
            json_schema["function"]["description"] = func_description

        # 从 JSON Schema 的 properties 中移除 preset_kwargs 的参数
        # （这些参数由框架固定传入，不需要暴露给 LLM）
        for arg_name in preset_kwargs or {}:
            if arg_name in json_schema["function"]["parameters"]["properties"]:
                json_schema["function"]["parameters"]["properties"].pop(
                    arg_name,
                )

        # 同步从 required 列表中移除 preset_kwargs 的参数
        if "required" in json_schema["function"]["parameters"]:
            for arg_name in preset_kwargs or {}:
                if (
                    arg_name
                    in json_schema["function"]["parameters"]["required"]
                ):
                    json_schema["function"]["parameters"]["required"].remove(
                        arg_name,
                    )

            # 若 required 列表为空，移除该字段（保持 schema 整洁）
            if len(json_schema["function"]["parameters"]["required"]) == 0:
                json_schema["function"]["parameters"].pop("required", None)

        # 构建 RegisteredToolFunction 数据对象
        func_obj = RegisteredToolFunction(
            name=func_name,
            group=group_name,
            source="function",
            original_func=original_func,
            json_schema=json_schema,
            preset_kwargs=preset_kwargs or {},
            original_name=original_name,
            extended_model=None,
            mcp_name=mcp_name,
            postprocess_func=postprocess_func,
            async_execution=async_execution,
        )

        # 处理同名冲突：根据 namesake_strategy 决定如何处理
        if func_name in self.tools:
            if namesake_strategy == "raise":
                # 默认策略：同名直接报错
                raise ValueError(
                    f"A function with name '{func_name}' is already "
                    f"registered in the toolkit.",
                )

            if namesake_strategy == "skip":
                # 跳过注册，保留原有函数
                logger.warning(
                    "A function with name '%s' is already "
                    "registered in the toolkit. Skipping registration.",
                    func_name,
                )

            elif namesake_strategy == "override":
                # 覆盖：用新函数替换旧函数
                logger.warning(
                    "A function with name '%s' is already registered "
                    "in the toolkit. Overriding with the new function.",
                    func_name,
                )
                self.tools[func_name] = func_obj

            elif namesake_strategy == "rename":
                # 重命名：追加随机短后缀，最多尝试 100 次确保唯一
                new_func_name = func_name
                for _ in range(100):
                    suffix = shortuuid.uuid()[:5]
                    new_func_name = f"{func_name}_{suffix}"
                    if new_func_name not in self.tools:
                        break

                # 100 次后仍未找到唯一名称，抛出运行时错误
                if new_func_name in self.tools:
                    raise RuntimeError(
                        f"Failed to register tool function '{func_name}' with "
                        "a unique name after 100 attempts.",
                    )
                logger.warning(
                    "A function with name '%s' is already "
                    "registered in the toolkit. Renaming the new function to "
                    "'%s'.",
                    func_name,
                    new_func_name,
                )

                # 更新函数对象中的名称信息，确保 schema 与注册名一致
                func_obj.original_name = original_name or func_name
                func_obj.name = new_func_name
                func_obj.json_schema["function"]["name"] = new_func_name

                self.tools[new_func_name] = func_obj

            else:
                raise ValueError(
                    f"Invalid namesake_strategy: {namesake_strategy}. "
                    "Supported strategies are 'raise', 'override', 'skip', "
                    "and 'rename'.",
                )

        else:
            # 无同名冲突，直接注册
            self.tools[func_name] = func_obj

    def remove_tool_function(
        self,
        tool_name: str,
        allow_not_exist: bool = True,
    ) -> None:
        """按函数名从 Toolkit 中移除一个工具函数。

        Args:
            tool_name (`str`):
                要移除的工具函数名称。
            allow_not_exist (`bool`, defaults to `True`):
                若为 True，函数不存在时静默跳过；若为 False，不存在时抛出 ValueError。

        Raises:
            ValueError: 若 allow_not_exist=False 且函数不存在。

        Example::

            toolkit.remove_tool_function("search")
            # 函数不存在时也不报错（allow_not_exist=True）

            toolkit.remove_tool_function("search", allow_not_exist=False)
            # 函数不存在时抛出 ValueError
        """

        if tool_name not in self.tools and not allow_not_exist:
            raise ValueError(
                f"Tool function '{tool_name}' does not exist in the "
                "toolkit.",
            )

        self.tools.pop(tool_name, None)

    def get_json_schemas(
        self,
    ) -> list[dict]:
        """获取当前激活工具组中所有工具函数的 JSON Schema 列表。

        用途：将返回结果传给 LLM，让其了解当前可用工具的名称、描述和参数规范。

        过滤规则：
        - "basic" 组的工具始终包含；
        - 自定义组只有处于激活状态（active=True）时，其工具才会被包含。

        特殊处理：
        - 若已注册 `reset_equipped_tools` 元工具，动态更新其 extended_model，
          使其参数 schema 反映当前所有自定义工具组的最新状态。
        - preset_kwargs 中的参数已在注册时从 schema 中移除，不会暴露给 LLM。
        - 若工具设置了 extended_model（Pydantic BaseModel），其字段会合并到 schema 中。

        Returns:
            `list[dict]`:
                工具函数 JSON Schema 列表，每个元素格式如下::

                    {
                        "type": "function",
                        "function": {
                            "name": "google_search",
                            "description": "Search on Google.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {
                                        "type": "string",
                                        "description": "The search query."
                                    }
                                },
                                "required": ["query"]
                            }
                        }
                    }

        Example::

            toolkit.register_tool_function(search)
            schemas = toolkit.get_json_schemas()
            # 将 schemas 传入 LLM API 的 tools 参数
        """
        # 若注册了元工具 reset_equipped_tools，动态构建其参数 schema，
        # 使每个自定义工具组成为一个 bool 参数
        if "reset_equipped_tools" in self.tools:
            fields = {}
            for group_name, group in self.groups.items():
                if group_name == "basic":
                    continue
                fields[group_name] = (
                    bool,
                    Field(
                        default=False,
                        description=group.description,
                    ),
                )
            extended_model = create_model("_DynamicModel", **fields)
            self.set_extended_model(
                "reset_equipped_tools",
                extended_model,
            )

        # 返回所有激活工具的 extended_json_schema
        return [
            tool.extended_json_schema
            for tool in self.tools.values()
            if tool.group == "basic" or self.groups[tool.group].active
        ]

    def set_extended_model(
        self,
        func_name: str,
        model: Type[BaseModel] | None,
    ) -> None:
        """为指定工具函数设置 Pydantic BaseModel 扩展模型。

        扩展模型的字段会被合并到工具的 JSON Schema 中（通过 extended_json_schema
        属性），使工具可以接受更复杂的参数结构，同时保持原有参数不变。

        使用场景：
        - 动态更新工具的参数 schema（如 reset_equipped_tools 元工具）；
        - 为工具添加额外的参数约束或说明（通过 Pydantic Field 的 description）。

        Args:
            func_name (`str`):
                目标工具函数的名称，必须已在 Toolkit 中注册。
            model (`Type[BaseModel] | None`):
                要设置的 Pydantic BaseModel 子类。传入 None 可清除扩展模型。

        Raises:
            TypeError: 若 model 不是 BaseModel 的子类（且不为 None）。
            ValueError: 若 func_name 对应的工具未注册。

        Example::

            from pydantic import BaseModel, Field

            class ExtraParams(BaseModel):
                verbose: bool = Field(default=False, description="Verbose mode")

            toolkit.set_extended_model("my_tool", ExtraParams)
        """
        if model is not None and not issubclass(model, BaseModel):
            raise TypeError(
                "The extended model must be a child class of pydantic "
                f"BaseModel, but got {type(model)}.",
            )

        if func_name in self.tools:
            self.tools[func_name].extended_model = model

        else:
            raise ValueError(
                f"Tool function '{func_name}' not found in the toolkit.",
            )

    async def remove_mcp_clients(
        self,
        client_names: list[str],
    ) -> None:
        """按 MCP 客户端名称批量移除其注册的工具函数。

        当某个 MCP 服务不再需要时，可通过此方法一次性清除该客户端贡献的全部工具函数。

        Args:
            client_names (`list[str]`):
                MCP 客户端名称列表（即初始化客户端时使用的名称）。

        Raises:
            TypeError: 若 client_names 不是字符串列表。

        Example::

            await toolkit.remove_mcp_clients(["filesystem_mcp", "browser_mcp"])
        """
        if isinstance(client_names, str):
            client_names = [client_names]

        if isinstance(client_names, list) and not all(
            isinstance(_, str) for _ in client_names
        ):
            raise TypeError(
                f"The client_names must be a list of strings, "
                f"but got {type(client_names)}.",
            )

        to_removed = []
        func_names = deepcopy(list(self.tools.keys()))
        for func_name in func_names:
            # 若工具函数的 mcp_name 在要删除的客户端列表中，则移除
            if self.tools[func_name].mcp_name in client_names:
                self.tools.pop(func_name)
                to_removed.append(func_name)

        logger.info(
            "Removed %d tool functions from %d MCP: %s",
            len(to_removed),
            len(client_names),
            ", ".join(to_removed),
        )

    async def _execute_tool_in_background(
        self,
        task_id: str,
        tool_func: RegisteredToolFunction,
        kwargs: dict,
        partial_postprocess_func: (
            Callable[[ToolResponse], ToolResponse | None]
            | Callable[[ToolResponse], Awaitable[ToolResponse | None]]
        )
        | None,
    ) -> None:
        """在后台 asyncio Task 中执行工具函数，并将结果存入 _async_results。

        这是 async_execution=True 时的内部实现，工作流程：
        1. 调用工具原始函数（支持同步、异步、流式生成器三种形式）；
        2. 对流式返回（Generator/AsyncGenerator），累积所有 chunk 为单个结果；
        3. 若有 postprocess_func，对最终结果进行后处理；
        4. 将最终结果存入 self._async_results[task_id]，并从 _async_tasks 中移除。

        异常处理：
        - MCP 调用错误：包装为包含错误信息的 ToolResponse；
        - asyncio.CancelledError：包装为中断说明的 ToolResponse；
        - 其他异常：包装为包含错误信息的 ToolResponse。

        Args:
            task_id (`str`):
                该后台任务的唯一标识符（由 call_tool_function 生成）。
            tool_func (`RegisteredToolFunction`):
                要执行的已注册工具函数对象。
            kwargs (`dict`):
                传递给工具函数的关键字参数（已合并 preset_kwargs 和用户输入）。
            partial_postprocess_func (`Callable | None`):
                已绑定 tool_call 的后处理函数（若无则为 None）。
        """
        try:
            # 根据函数类型选择调用方式
            if inspect.iscoroutinefunction(tool_func.original_func):
                # 异步协程函数
                try:
                    res = await tool_func.original_func(**kwargs)
                except asyncio.CancelledError:
                    res = ToolResponse(
                        content=[
                            TextBlock(
                                type="text",
                                text="<system-info>"
                                "The tool call has been interrupted "
                                "by the user."
                                "</system-info>",
                            ),
                        ],
                        stream=True,
                        is_last=True,
                        is_interrupted=True,
                    )
            else:
                # 同步函数或异步生成器函数：直接调用（不 await）
                res = tool_func.original_func(**kwargs)

        except mcp.shared.exceptions.McpError as e:
            # MCP 框架级别的调用错误
            res = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Error occurred when calling MCP tool: {e}",
                    ),
                ],
            )

        except Exception as e:
            # 其他未预期的异常
            res = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Error: {e}",
                    ),
                ],
            )

        # 累积流式结果或直接使用非流式结果
        final_result: ToolResponse = ToolResponse(content=[])

        try:
            if isinstance(res, AsyncGenerator):
                # 异步生成器：逐 chunk 累积所有内容
                accumulated_content = []
                last_chunk = None
                async for chunk in res:
                    accumulated_content.extend(chunk.content)
                    last_chunk = chunk

                final_result = ToolResponse(
                    content=accumulated_content,
                    stream=False,
                    is_last=True,
                    is_interrupted=last_chunk.is_interrupted
                    if last_chunk
                    else False,
                )

            elif isinstance(res, Generator):
                # 同步生成器：逐 chunk 累积所有内容
                accumulated_content = []
                last_chunk = None
                for chunk in res:
                    accumulated_content.extend(chunk.content)
                    last_chunk = chunk

                final_result = ToolResponse(
                    content=accumulated_content,
                    stream=False,
                    is_last=True,
                    is_interrupted=last_chunk.is_interrupted
                    if last_chunk
                    else False,
                )

            elif isinstance(res, ToolResponse):
                # 非流式：直接使用
                final_result = res

            else:
                raise TypeError(
                    "The tool function must return a ToolResponse "
                    "object, or an AsyncGenerator/Generator of "
                    "ToolResponse objects, "
                    f"but got {type(res)}.",
                )

            # 若存在后处理函数，对最终结果进行处理
            if partial_postprocess_func:
                from .._utils._common import _execute_async_or_sync_func

                processed_result = await _execute_async_or_sync_func(
                    partial_postprocess_func,
                    final_result,
                )
                if processed_result:
                    final_result = processed_result

        except asyncio.CancelledError:
            # 执行过程中被取消
            final_result = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text="<system-info>"
                        "The tool call has been cancelled by the user."
                        "</system-info>",
                    ),
                ],
                is_interrupted=True,
                is_last=True,
            )

        except Exception as e:
            # 执行过程中发生其他异常
            final_result = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Error during async execution: {e}",
                    ),
                ],
            )

        finally:
            # 保存结果并清理任务记录
            self._async_results[task_id] = final_result
            if task_id in self._async_tasks:
                self._async_tasks.pop(task_id)

    @trace_toolkit
    @_apply_middlewares
    async def call_tool_function(
        self,
        tool_call: ToolUseBlock,
    ) -> AsyncGenerator[ToolResponse, None]:
        """执行工具函数并以统一流式接口（AsyncGenerator）返回结果。

        这是 Toolkit 的核心执行入口，由以下两个装饰器包裹：
        - ``@trace_toolkit``：最外层，负责追踪/观测整个调用过程；
        - ``@_apply_middlewares``：次外层，动态应用已注册的中间件链。

        执行流程：
        1. 检查工具是否存在，若不存在返回 FunctionNotFoundError；
        2. 检查工具所在组是否激活，若未激活返回 FunctionInactiveError；
        3. 合并 preset_kwargs 和用户输入参数；
        4. 若 async_execution=True，将工具放入后台 Task，立即返回 task_id 提示；
        5. 否则，直接执行工具并根据返回类型（AsyncGenerator/Generator/ToolResponse）
           统一转换为 AsyncGenerator[ToolResponse, None] 流式接口返回。

        .. note:: 返回的 ToolResponse chunk 是**累积式**的，即每次 yield 的 chunk
                  包含到目前为止的所有内容，而非增量片段。

        Args:
            tool_call (`ToolUseBlock`):
                工具调用块，包含 name（函数名）和 input（参数字典）。

        Yields:
            `ToolResponse`:
                累积式工具响应 chunk。

        Example::

            import asyncio
            from agentscope.message import ToolUseBlock

            async def main():
                tool_call = ToolUseBlock(
                    type="tool_use", id="1", name="add", input={"a": 1, "b": 2}
                )
                async for resp in toolkit.call_tool_function(tool_call):
                    print(resp)

            asyncio.run(main())
        """

        # Check
        if tool_call["name"] not in self.tools:
            return _object_wrapper(
                ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text="FunctionNotFoundError: Cannot find the "
                            f"function named {tool_call['name']}",
                        ),
                    ],
                ),
                None,
            )

        # Obtain the tool function
        tool_func = self.tools[tool_call["name"]]

        # Check if the tool function is in an inactive group
        if (
            tool_func.group != "basic"
            and not self.groups[tool_func.group].active
        ):
            return _object_wrapper(
                ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text="FunctionInactiveError: The function "
                            f"'{tool_call['name']}' is in the inactive "
                            f"group '{tool_func.group}'. Activate the tool "
                            "group by calling 'reset_equipped_tools' "
                            "first to use this tool.",
                        ),
                    ],
                ),
                None,
            )

        # 合并 preset_kwargs（框架预置）与用户输入参数（LLM 提供）
        kwargs = {
            **tool_func.preset_kwargs,
            **(tool_call.get("input", {}) or {}),
        }

        # 准备后处理函数：使用 partial 绑定 tool_call，将签名从
        # (ToolUseBlock, ToolResponse) → (ToolResponse)，方便后续统一调用
        if tool_func.postprocess_func:
            partial_postprocess_func: (
                Callable[[ToolResponse], ToolResponse | None]
                | Callable[[ToolResponse], Awaitable[ToolResponse | None]]
            ) | None = partial(
                tool_func.postprocess_func,
                tool_call,
            )
        else:
            partial_postprocess_func = None

        # 若开启了后台异步执行模式（实验性功能）
        if tool_func.async_execution:
            # 生成唯一任务 ID
            task_id = shortuuid.uuid()

            # 创建后台 asyncio Task 并存储（用于后续查询/取消）
            task = asyncio.create_task(
                self._execute_tool_in_background(
                    task_id=task_id,
                    tool_func=tool_func,
                    kwargs=kwargs,
                    partial_postprocess_func=partial_postprocess_func,
                ),
            )
            self._async_tasks[task_id] = task

            # 立即返回 task_id 提示，告知 Agent 如何查询/等待/取消任务
            return _object_wrapper(
                ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text=f"<system-reminder>"
                            f"Tool '{tool_call['name']}' is executing "
                            f"asynchronously. "
                            f"Task ID: {task_id}. "
                            f"Use view_task('{task_id}') to check "
                            f"status, "
                            f"wait_task('{task_id}') to wait for "
                            f"completion, "
                            f"or cancel_task('{task_id}') to cancel "
                            f"the task."
                            f"</system-reminder>",
                        ),
                    ],
                ),
                None,
            )

        # 同步/非后台执行：直接调用工具函数
        try:
            if inspect.iscoroutinefunction(tool_func.original_func):
                # 异步协程函数：await 等待结果
                try:
                    res = await tool_func.original_func(**kwargs)
                except asyncio.CancelledError:
                    res = ToolResponse(
                        content=[
                            TextBlock(
                                type="text",
                                text="<system-info>"
                                "The tool call has been interrupted "
                                "by the user."
                                "</system-info>",
                            ),
                        ],
                        stream=True,
                        is_last=True,
                        is_interrupted=True,
                    )

            else:
                # 同步函数或异步生成器函数：直接调用（不 await）
                res = tool_func.original_func(**kwargs)

        except mcp.shared.exceptions.McpError as e:
            # MCP 框架级别的错误
            res = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Error occurred when calling MCP tool: {e}",
                    ),
                ],
            )

        except Exception as e:
            # 其他未预期的异常
            res = ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Error: {e}",
                    ),
                ],
            )

        # 根据返回类型统一包装为 AsyncGenerator[ToolResponse, None]

        # 异步生成器：使用专用包装器处理流式响应
        if isinstance(res, AsyncGenerator):
            return _async_generator_wrapper(res, partial_postprocess_func)

        # 同步生成器：使用专用包装器将其转为异步接口
        if isinstance(res, Generator):
            return _sync_generator_wrapper(res, partial_postprocess_func)

        # 普通 ToolResponse：包装为单 chunk 的异步生成器
        if isinstance(res, ToolResponse):
            return _object_wrapper(res, partial_postprocess_func)

        raise TypeError(
            "The tool function must return a ToolResponse object, or an "
            "AsyncGenerator/Generator of ToolResponse objects, "
            f"but got {type(res)}.",
        )

    async def register_mcp_client(
        self,
        mcp_client: MCPClientBase,
        group_name: str = "basic",
        enable_funcs: list[str] | None = None,
        disable_funcs: list[str] | None = None,
        preset_kwargs_mapping: dict[str, dict[str, Any]] | None = None,
        postprocess_func: (
            Callable[
                [ToolUseBlock, ToolResponse],
                ToolResponse | None,
            ]
            | Callable[
                [ToolUseBlock, ToolResponse],
                Awaitable[ToolResponse | None],
            ]
        )
        | None = None,
        namesake_strategy: Literal[
            "override",
            "skip",
            "raise",
            "rename",
        ] = "raise",
    ) -> None:
        """从 MCP 客户端注册工具函数到 Toolkit。

        连接到 MCP 服务后，遍历其提供的所有工具函数，按 enable_funcs /
        disable_funcs 过滤后，依次调用 register_tool_function() 完成注册。

        .. note:: 对于 StatefulClientBase 类型的客户端，必须先调用
                  client.connect() 建立连接，否则抛出 RuntimeError。

        Args:
            mcp_client (`MCPClientBase`):
                已连接的 MCP 客户端实例。
            group_name (`str`, defaults to `"basic"`):
                注册到的工具组名称。
            enable_funcs (`list[str] | None`, optional):
                白名单：只注册列表中指定名称的工具函数。为 None 时注册全部。
            disable_funcs (`list[str] | None`, optional):
                黑名单：排除列表中指定名称的工具函数。为 None 时不排除任何函数。
                注意：enable_funcs 与 disable_funcs 不能同时包含同一函数名。
            preset_kwargs_mapping (`dict[str, dict[str, Any]] | None`, optional):
                按工具函数名指定各自的预置参数，key 为函数名，value 为参数字典。
            postprocess_func (`Callable | None`, optional):
                应用于所有注册工具的统一后处理函数。
            namesake_strategy (`Literal['raise', 'override', 'skip', 'rename']`,
            defaults to `'raise'`):
                同名冲突处理策略，同 register_tool_function() 的同名参数。

        Raises:
            RuntimeError: 若 mcp_client 为 StatefulClientBase 且未连接。
            AssertionError: 若 enable_funcs 与 disable_funcs 有交集。

        Example::

            import asyncio
            from agentscope.mcp import StdioMCPClient

            async def main():
                client = StdioMCPClient("my_mcp", ...)
                await client.connect()
                await toolkit.register_mcp_client(
                    client,
                    enable_funcs=["read_file", "write_file"],
                )

            asyncio.run(main())
        """
        if (
            isinstance(mcp_client, StatefulClientBase)
            and not mcp_client.is_connected
        ):
            raise RuntimeError(
                "The MCP client is not connected to the server. Use the "
                "`connect()` method first.",
            )

        # 校验 enable_funcs 与 disable_funcs 的格式及不重叠约束
        if enable_funcs is not None and disable_funcs is not None:
            assert isinstance(enable_funcs, list) and all(
                isinstance(_, str) for _ in enable_funcs
            ), (
                "Enable functions should be a list of strings, but got "
                f"{enable_funcs}."
            )

            assert isinstance(disable_funcs, list) and all(
                isinstance(_, str) for _ in disable_funcs
            ), (
                "Disable functions should be a list of strings, but got "
                f"{disable_funcs}."
            )
            intersection = set(enable_funcs).intersection(
                set(disable_funcs),
            )
            assert len(intersection) == 0, (
                f"The functions in enable_funcs and disable_funcs "
                f"should not overlap, but got {intersection}."
            )

        if not (
            preset_kwargs_mapping is None
            or isinstance(preset_kwargs_mapping, dict)
        ):
            raise TypeError(
                f"The preset_kwargs_mapping must be a dictionary or None, "
                f"but got {type(preset_kwargs_mapping)}.",
            )

        tool_names = []
        for mcp_tool in await mcp_client.list_tools():
            # 白名单过滤：只注册 enable_funcs 中的工具（若指定）
            if enable_funcs is not None and mcp_tool.name not in enable_funcs:
                continue

            # 黑名单过滤：跳过 disable_funcs 中的工具（若指定）
            if disable_funcs is not None and mcp_tool.name in disable_funcs:
                continue

            tool_names.append(mcp_tool.name)

            # 获取该工具对应的可调用函数对象（已包装为返回 ToolResponse 的形式）
            func_obj = await mcp_client.get_callable_function(
                func_name=mcp_tool.name,
                wrap_tool_result=True,
            )

            # 从 preset_kwargs_mapping 中提取该工具的预置参数（若有）
            preset_kwargs = None
            if preset_kwargs_mapping is not None:
                preset_kwargs = preset_kwargs_mapping.get(mcp_tool.name, {})

            self.register_tool_function(
                tool_func=func_obj,
                group_name=group_name,
                preset_kwargs=preset_kwargs,
                postprocess_func=postprocess_func,
                namesake_strategy=namesake_strategy,
            )

        logger.info(
            "Registered %d tool functions from MCP: %s.",
            len(tool_names),
            ", ".join(tool_names),
        )

    def state_dict(self) -> dict[str, Any]:
        """导出 Toolkit 的状态字典（仅保存各工具组的激活状态）。

        注意：工具函数本身不进行序列化（函数对象无法序列化），只保存
        哪些工具组处于激活状态。恢复时需先重新注册工具函数，再调用
        load_state_dict() 恢复工具组激活状态。

        Returns:
            `dict[str, Any]`:
                格式为 ``{"active_groups": ["group_a", "group_b", ...]}``,
                值为当前激活的工具组名称列表。

        Example::

            state = toolkit.state_dict()
            # state => {"active_groups": ["search", "code"]}
        """
        return {
            "active_groups": [
                name for name, group in self.groups.items() if group.active
            ],
        }

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        strict: bool = True,
    ) -> None:
        """从状态字典中恢复各工具组的激活状态。

        使用场景：Agent 会话恢复时，先重新注册所有工具函数，再调用此方法
        恢复工具组的激活/停用状态。

        Args:
            state_dict (`dict`):
                状态字典，格式须为 ``{"active_groups": [...]}``,
                其中 active_groups 为激活组名称列表。
            strict (`bool`, defaults to `True`):
                若为 True，state_dict 中出现非 "active_groups" 的额外 key
                时抛出 ValueError。

        Raises:
            ValueError: state_dict 格式不合法，或 strict=True 且包含额外 key。

        Example::

            state = {"active_groups": ["search"]}
            toolkit.load_state_dict(state)
            # "search" 组将被激活，其他组将被停用
        """
        if (
            not isinstance(state_dict, dict)
            or "active_groups" not in state_dict
            or not isinstance(state_dict["active_groups"], list)
        ):
            raise ValueError(
                "The state_dict for toolkit must be a dictionary with "
                "active_groups key and its value must be a list, "
                f"but got {type(state_dict)}.",
            )

        if strict and list(state_dict.keys()) != ["active_groups"]:
            raise ValueError(
                "Get additional keys in the state_dict: "
                f'{list(state_dict.keys())}, but only "active_groups" '
                "is expected.",
            )

        # 依据 active_groups 列表恢复每个组的激活状态
        for group_name, group in self.groups.items():
            if group_name in state_dict["active_groups"]:
                group.active = True
            else:
                group.active = False

    def get_activated_notes(self) -> str:
        """获取当前所有激活工具组的使用注意事项，用于构建系统提示词。

        遍历所有激活且有 notes 的工具组，将其 notes 组合为统一的提示文本。
        该文本可附加到 Agent 的系统提示词中，指导 Agent 正确使用这些工具。

        Returns:
            `str`:
                所有激活工具组 notes 的拼接字符串。若无激活组或均无 notes，
                则返回空字符串。

        Example::

            toolkit.create_tool_group(
                "code", "Code execution tools",
                notes="Always sandbox code before running."
            )
            toolkit.update_tool_groups(["code"], active=True)
            notes = toolkit.get_activated_notes()
            # notes => "## About Tool Group 'code'\nAlways sandbox..."
        """
        collected_notes = []
        for group_name, group in self.groups.items():
            if group.active and group.notes:
                collected_notes.append(
                    "\n".join(
                        [f"## About Tool Group '{group_name}'", group.notes],
                    ),
                )
        return "\n".join(collected_notes)

    def reset_equipped_tools(self, **kwargs: Any) -> ToolResponse:
        """供 Agent 动态切换工具组激活状态的元工具函数。

        这是一个特殊的工具函数（元工具），Agent 可以通过调用它来自主管理
        当前任务所需的工具组。每次调用都会**完整重置**所有工具组的状态：
        - 未在参数中显式设为 True 的工具组都会被停用；
        - 这是绝对状态设置，而非增量变更。

        **使用建议**：按需激活，用完即停用，以节省 LLM 上下文窗口空间。

        参数（通过 **kwargs 传入）：
            每个已注册的自定义工具组名称作为 key，bool 值作为 value。
            True 表示激活该组，False 或不传表示停用。

        Returns:
            `ToolResponse`:
                包含当前激活组的名称及各组注意事项的文本响应。
                若所有组均已停用，返回提示说明。

        Example::

            # 仅激活 "search" 组（"code" 组将被停用）
            toolkit.reset_equipped_tools(search=True, code=False)
        """

        # 第一步：将所有工具组全部停用（确保完整重置状态）
        self.update_tool_groups(list(self.groups.keys()), active=False)

        to_activate = []
        for key, value in kwargs.items():
            if not isinstance(value, bool):
                return ToolResponse(
                    content=[
                        TextBlock(
                            type="text",
                            text=f"Invalid arguments: the argument {key} "
                            f"should be a bool value, but got {type(value)}.",
                        ),
                    ],
                )

            if value:
                to_activate.append(key)

        self.update_tool_groups(to_activate, active=True)

        notes = self.get_activated_notes()

        text_response = ""
        if to_activate:
            text_response += (
                "Now tool groups "
                + ", ".join([f"'{_}'" for _ in to_activate])
                + " are activated."
            )

        if notes:
            text_response += (
                f" You MUST follow these notes to use these tools:\n"
                f"<notes>{notes}</notes>"
            )

        if not text_response:
            text_response = "All tool groups are now deactivated currently."

        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text=text_response,
                ),
            ],
        )

    def clear(self) -> None:
        """清空 Toolkit，移除所有已注册的工具函数和工具组。

        注意：此操作不可逆，清空后需重新注册工具函数和工具组。
        """
        self.tools.clear()
        self.groups.clear()

    def _validate_tool_function(self, func_name: str) -> None:
        """检查指定名称的工具函数是否已注册，若已注册则抛出 ValueError。

        Args:
            func_name (`str`): 要检查的工具函数名称。

        Raises:
            ValueError: 若该名称已注册。
        """
        if func_name in self.tools:
            raise ValueError(
                f"A function with name '{func_name}' is already registered "
                "in the toolkit.",
            )

    def register_agent_skill(
        self,
        skill_dir: str,
    ) -> None:
        """从指定目录注册一个 Agent Skill（智能体技能）。

        注册流程：
        1. 校验目录存在；
        2. 检查目录中是否存在 SKILL.md 文件；
        3. 从 SKILL.md 的 YAML Front Matter 中读取 name 和 description；
        4. 将技能信息添加到 self.skills，并可通过 get_agent_skill_prompt()
           获取汇总的技能提示词，附加到 Agent 系统提示词中。

        .. note:: 技能目录要求：

         - 顶层必须包含 SKILL.md 文件；
         - SKILL.md 必须有 YAML Front Matter，包含 ``name`` 和 ``description``
           两个字段；
         - 技能名称（name）在 Toolkit 中必须唯一。

        Args:
            skill_dir (`str`):
                技能目录的路径（绝对路径或相对路径均可）。

        Raises:
            ValueError: 目录不存在、无 SKILL.md 或 Front Matter 缺少必要字段。

        Example::

            toolkit.register_agent_skill("/path/to/my_skill")
            prompt = toolkit.get_agent_skill_prompt()
            # 将 prompt 附加到 Agent 系统提示词中
        """
        import frontmatter

        # 检查目录是否存在
        if not os.path.isdir(skill_dir):
            raise ValueError(
                f"The skill directory '{skill_dir}' does not exist or is "
                "not a directory.",
            )

        # 检查 SKILL.md 文件是否存在
        path_skill_md = os.path.join(skill_dir, "SKILL.md")
        if not os.path.isfile(path_skill_md):
            raise ValueError(
                f"The skill directory '{skill_dir}' must include a "
                "SKILL.md file at the top level.",
            )

        # 解析 SKILL.md 的 YAML Front Matter，提取 name 和 description
        with open(path_skill_md, "r", encoding="utf-8") as f:
            post = frontmatter.load(f)

        name = post.get("name", None)
        description = post.get("description", None)

        if not name or not description:
            raise ValueError(
                f"The SKILL.md file in '{skill_dir}' must have a YAML Front "
                "Matter including `name` and `description` fields.",
            )

        name, description = str(name), str(description)
        if name in self.skills:
            raise ValueError(
                f"An agent skill with name '{name}' is already registered "
                "in the toolkit.",
            )

        self.skills[name] = AgentSkill(
            name=name,
            description=description,
            dir=skill_dir,
        )

        logger.info(
            "Registered agent skill '%s' from directory '%s'.",
            name,
            skill_dir,
        )

    def remove_agent_skill(self, name: str) -> None:
        """按名称移除已注册的 Agent Skill。

        若技能不存在，只记录警告日志，不抛出异常。

        Args:
            name (`str`):
                要移除的技能名称（与 SKILL.md Front Matter 中的 name 一致）。

        Example::

            toolkit.remove_agent_skill("my_skill")
        """
        if name in self.skills:
            self.skills.pop(name)
        else:
            logger.warning(
                "Agent skill '%s' not found in the toolkit, skipping removal.",
                name,
            )

    def get_agent_skill_prompt(self) -> str | None:
        """生成所有已注册 Agent Skill 的汇总提示词，供附加到 Agent 系统提示词中。

        提示词结构：
        1. 整体说明（_agent_skill_instruction）；
        2. 每个技能的展示块（由 _agent_skill_template 格式化，含名称、描述、目录）。

        .. note:: 若无已注册技能，返回 None。

        Returns:
            `str | None`:
                汇总后的技能提示词字符串，或 None（无技能时）。

        Example::

            toolkit.register_agent_skill("/skills/my_skill")
            prompt = toolkit.get_agent_skill_prompt()
            # 将 prompt 加入 Agent 系统提示词
            system_prompt = base_prompt + "\n" + (prompt or "")
        """
        if len(self.skills) == 0:
            return None

        skill_descriptions = [
            self._agent_skill_instruction,
        ] + [
            self._agent_skill_template.format(
                name=_["name"],
                description=_["description"],
                dir=_["dir"],
            )
            for _ in self.skills.values()
        ]
        return "\n".join(skill_descriptions)

    def register_middleware(
        self,
        middleware: Callable[
            ...,
            Coroutine[Any, Any, AsyncGenerator[ToolResponse, None]]
            | AsyncGenerator[ToolResponse, None],
        ],
    ) -> None:
        """注册洋葱模型中间件，在 call_tool_function 执行前后注入自定义逻辑。

        中间件机制：
        - 每次注册的中间件会追加到 _middlewares 列表；
        - 执行时，_apply_middlewares 装饰器以逆序包裹，形成洋葱模型调用链；
        - 先注册的中间件位于洋葱外层（先执行前处理，后执行后处理）。

        中间件函数签名：
            ``async def middleware(kwargs: dict, next_handler: Callable)
            -> AsyncGenerator[ToolResponse, None]``

        - ``kwargs`` 当前包含：``tool_call`` (ToolUseBlock)；
        - 调用 ``next_handler(**kwargs)`` 继续执行下一层；
        - 可在 yield 前后分别实现前处理和后处理；
        - 也可不调用 next_handler，直接 yield 自定义响应以拦截工具执行。

        .. note:: 中间件链在 @_apply_middlewares 内应用，@trace_toolkit 始终
                  位于最外层以保证完整的可观测性。

        Args:
            middleware (`Callable`):
                中间件函数，接受 ``kwargs`` (dict) 和 ``next_handler``
                (Callable) 两个参数，返回 AsyncGenerator[ToolResponse, None]。

        Example::

            # 日志中间件（推荐写法）
            async def logging_middleware(
                kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator[ToolResponse, None]:
                tool_call = kwargs["tool_call"]
                print(f"Calling: {tool_call['name']}")
                async for resp in await next_handler(**kwargs):
                    yield resp
                print(f"Done: {tool_call['name']}")

            toolkit.register_middleware(logging_middleware)

            # 权限拦截中间件
            async def auth_middleware(
                kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator[ToolResponse, None]:
                if not is_authorized(kwargs["tool_call"]):
                    yield ToolResponse(
                        content=[TextBlock(type="text", text="Unauthorized")]
                    )
                    return
                async for resp in await next_handler(**kwargs):
                    yield resp

            toolkit.register_middleware(auth_middleware)
        """
        # 将中间件追加到列表，@_apply_middlewares 装饰器在执行时动态构建调用链
        self._middlewares.append(middleware)

    async def view_task(self, task_id: str) -> ToolResponse:
        """查询后台异步工具任务的执行状态。

        该方法供 Agent 调用，用于检查 async_execution=True 模式下创建的
        后台任务是否已完成。

        - 若任务仍在运行（在 _async_tasks 中），返回「still running」提示；
        - 若任务已完成（在 _async_results 中），返回结果并从 _async_results 中移除；
        - 若 task_id 不存在，返回 InvalidTaskIdError 提示。

        Args:
            task_id (`str`):
                由 call_tool_function 生成的后台任务唯一标识符。

        Returns:
            `ToolResponse`:
                任务状态说明或任务执行结果。
        """
        if (
            task_id not in self._async_tasks
            and task_id not in self._async_results
        ):
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"InvalidTaskIdError: Cannot find async "
                        f"task with ID {task_id}.",
                    ),
                ],
            )

        if task_id in self._async_tasks:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Task {task_id} is still running.",
                    ),
                ],
            )

        # 任务已完成，返回结果并从缓存中移除
        return self._async_results.pop(task_id)

    async def cancel_task(self, task_id: str) -> ToolResponse:
        """取消正在后台执行的异步工具任务。

        - 若任务仍在运行，调用 asyncio.Task.cancel() 取消，并从 _async_tasks 移除；
        - 若任务已完成，无法取消，返回相应提示；
        - 若 task_id 不存在，返回 InvalidTaskIdError 提示。

        Args:
            task_id (`str`):
                要取消的后台任务唯一标识符。

        Returns:
            `ToolResponse`:
                取消结果说明。
        """
        if (
            task_id not in self._async_tasks
            and task_id not in self._async_results
        ):
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"InvalidTaskIdError: Cannot find async "
                        f"task with ID {task_id}.",
                    ),
                ],
            )

        if task_id in self._async_results:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Task {task_id} has already completed "
                        f"and cannot be cancelled.",
                    ),
                ],
            )

        # 取消正在运行的 asyncio Task，并从 _async_tasks 中移除
        task = self._async_tasks.pop(task_id)
        task.cancel()

        return ToolResponse(
            content=[
                TextBlock(
                    type="text",
                    text=f"Task {task_id} has been cancelled.",
                ),
            ],
        )

    async def wait_task(
        self,
        task_id: str,
        timeout: float = 10,
    ) -> ToolResponse:
        """等待后台异步工具任务完成，支持超时控制。

        该方法供 Agent 调用，阻塞等待指定任务完成或超时。

        .. note:: 建议 timeout 不要设得过大，可以多次轮询（view_task）来
                  避免长时间阻塞。

        - 若任务已完成（在 _async_results 中），立即返回结果；
        - 若任务仍在运行，等待最多 timeout 秒；
          - 若超时仍未完成，返回超时提示（任务继续在后台运行）；
          - 若在 timeout 内完成，返回执行结果；
        - 若 task_id 不存在，返回 InvalidTaskIdError 提示。

        Args:
            task_id (`str`):
                要等待的后台任务唯一标识符。
            timeout (`float`, defaults to `10`):
                最长等待时间（秒）。超时后返回提示但不取消任务。

        Returns:
            `ToolResponse`:
                任务执行结果，或超时/错误提示。
        """
        if (
            task_id not in self._async_tasks
            and task_id not in self._async_results
        ):
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"InvalidTaskIdError: Cannot find async "
                        f"task with ID {task_id}.",
                    ),
                ],
            )

        # 若任务已完成，直接返回缓存的结果
        if task_id in self._async_results:
            return self._async_results.pop(task_id)

        # 等待任务完成或超时（使用 shield 防止被外部取消）
        task = self._async_tasks[task_id]
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except asyncio.TimeoutError:
            return ToolResponse(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Task {task_id} is still running after "
                        f"waiting for {timeout} seconds.",
                    ),
                ],
            )

        # 等待结束后返回任务结果
        return self._async_results.pop(task_id)
