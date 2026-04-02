# -*- coding: utf-8 -*-
"""The JSON file based A2A agent card resolver.

文件概述
========
本文件实现了 `FileAgentCardResolver`，它是 `AgentCardResolverBase` 的一个具体实现，
负责从**本地 JSON 文件**中加载 A2A 协议规范的 `AgentCard` 对象。

背景：AgentCard 是什么
======================
AgentCard 是 A2A（Agent-to-Agent）协议中对 Agent 的"身份名片"描述，包含：
- name：Agent 名称
- url：Agent 服务的访问地址（A2AAgent 发送请求的目标）
- version：版本号
- capabilities：能力描述（如是否支持 streaming、pushNotifications 等）
- default_input_modes：默认接受的输入格式（如 ["text/plain"]）
- default_output_modes：默认输出的格式
- skills：Agent 具备的技能列表

AgentCard 由 `a2a.types.AgentCard`（Pydantic Model）定义，使用
`model_validate()` 进行 JSON 解析与字段校验。

为什么需要 FileAgentCardResolver
=================================
A2A 协议中 AgentCard 可以从多种来源获取：
1. 从远端 HTTP `.well-known` URL 拉取（WellKnownAgentCardResolver）
2. 从服务注册中心（如 Nacos）获取（NacosAgentCardResolver）
3. 直接从本地 JSON 文件读取 ← 本文件的职责

FileAgentCardResolver 适用于以下场景：
- 本地开发/测试环境，不需要启动完整的远端 Agent 服务
- 离线环境，无法访问远端 URL 或注册中心
- 已提前获取并保存了 AgentCard JSON 的情况
- CI/CD 流水线中固定配置的远端 Agent 信息

使用流程
========
    1. 准备本地 JSON 文件（agent_card.json）
    2. 构造 FileAgentCardResolver(file_path="agent_card.json")
    3. 调用 await resolver.get_agent_card() → 获得 AgentCard 对象
    4. 将 AgentCard 传给 A2AAgent(agent_card=...) 初始化 Agent 代理

调用链路
========
    用户代码
       └─ FileAgentCardResolver.__init__(file_path)     # 记录文件路径
       └─ await resolver.get_agent_card()               # 异步读取并解析
             ├─ Path(file_path).exists()                # 检查文件是否存在
             ├─ Path.is_file()                          # 确认是文件而非目录
             ├─ json.load(f)                            # JSON 解析为 dict
             └─ AgentCard.model_validate(data)          # Pydantic 校验 → AgentCard
       └─ A2AAgent(agent_card=agent_card)               # 创建远端 Agent 代理
       └─ await a2a_agent(msg)                          # 与远端 Agent 通信

错误处理
========
- 文件不存在 → FileNotFoundError（含路径信息）
- 路径是目录而非文件 → ValueError
- JSON 格式错误 → json.JSONDecodeError（由 json.load 抛出，未额外包装）
- AgentCard 字段缺失或类型错误 → pydantic.ValidationError（由 model_validate 抛出）

依赖说明
========
- `a2a.types.AgentCard`：可选依赖（`pip install a2a-sdk`），仅在
  `get_agent_card()` 被调用时才真正导入（延迟导入），避免在未安装 a2a
  库的环境中因 import 失败导致整个模块无法加载。
- TYPE_CHECKING 块中的 `from a2a.types import AgentCard` 仅供静态类型检查器
  使用，运行时实际导入在 get_agent_card() 函数体内完成。

完整使用示例
============
    .. code-block:: python

        import asyncio
        from agentscope.a2a import FileAgentCardResolver
        from agentscope.agent import A2AAgent
        from agentscope.message import Msg

        # 1. 准备 agent_card.json（见下方 JSON 示例）
        # 2. 创建 resolver
        resolver = FileAgentCardResolver("./agent_card.json")

        async def main():
            # 3. 获取 AgentCard
            agent_card = await resolver.get_agent_card()

            # 4. 用 AgentCard 初始化 A2AAgent（远端 Agent 的本地代理）
            remote_agent = A2AAgent(agent_card=agent_card)

            # 5. 向远端 Agent 发消息（与本地 Agent 用法一致）
            response = await remote_agent(
                Msg(role="user", name="user", content="你好，请介绍一下自己")
            )
            print(response.get_text_content())

        asyncio.run(main())
"""
import json
from pathlib import Path
from typing import TYPE_CHECKING

from ._base import AgentCardResolverBase

# TYPE_CHECKING 分支：仅供 mypy/pyright 等静态类型检查器使用
# 运行时 AgentCard 实际在 get_agent_card() 内部延迟导入，
# 以避免未安装 a2a-sdk 时 import 阶段就抛出 ImportError
if TYPE_CHECKING:
    from a2a.types import AgentCard
else:
    AgentCard = "a2a.types.AgentCard"


class FileAgentCardResolver(AgentCardResolverBase):
    """Agent card resolver that loads AgentCard from a JSON file.

    The JSON file should contain an AgentCard object with the following
    required fields:

    - name (str): The name of the agent
    - url (str): The URL of the agent
    - version (str): The version of the agent
    - capabilities (dict): The capabilities of the agent
    - default_input_modes (list[str]): Default input modes
    - default_output_modes (list[str]): Default output modes
    - skills (list): List of agent skills

    Example JSON file content:

        .. code-block:: json

            {
                "name": "RemoteAgent",
                "url": "http://localhost:8000",
                "description": "A remote A2A agent",
                "version": "1.0.0",
                "capabilities": {},
                "default_input_modes": ["text/plain"],
                "default_output_modes": ["text/plain"],
                "skills": []
            }

    """

    def __init__(
        self,
        file_path: str,
    ) -> None:
        """Initialize the FileAgentCardResolver with the path to the JSON file.

        Args:
            file_path (`str`):
                The path to the JSON file containing the agent card.
        """
        # 只记录路径，不在 __init__ 时读取文件
        # 延迟读取的好处：即使文件暂时不存在，对象也可以正常创建；
        # 只在真正需要 AgentCard 时（调用 get_agent_card()）才触发 IO
        self._file_path = file_path

    async def get_agent_card(self) -> AgentCard:
        """Get the agent card from the JSON file.

        Returns:
            `AgentCard`:
                The agent card loaded from the file.
        """
        # 延迟导入：只在方法调用时才 import a2a，避免安装检查在模块加载期就失败
        from a2a.types import AgentCard

        # 使用 pathlib.Path 进行跨平台路径处理，比 os.path 更现代
        path = Path(self._file_path)

        # 检查文件是否存在（不区分是文件还是目录）
        if not path.exists():
            raise FileNotFoundError(
                f"Agent card file not found: {self._file_path}",
            )

        # 进一步确认是文件而非目录（防止传入目录路径）
        if not path.is_file():
            raise ValueError(f"Path is not a file: {self._file_path}")

        # 读取并解析 JSON，然后用 Pydantic 校验字段完整性与类型
        # model_validate() 会：
        #   1. 检查必填字段（name、url、version 等）是否存在
        #   2. 检查各字段类型是否符合 AgentCard 的 schema
        #   3. 将 dict 转换为强类型的 AgentCard 对象
        # 若 JSON 格式错误，json.load 抛 json.JSONDecodeError
        # 若字段不合规，model_validate 抛 pydantic.ValidationError
        with path.open("r", encoding="utf-8") as f:
            agent_json_data = json.load(f)
            return AgentCard.model_validate(agent_json_data)
