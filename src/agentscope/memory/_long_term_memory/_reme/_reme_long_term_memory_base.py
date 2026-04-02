# -*- coding: utf-8 -*-
"""Base long-term memory implementation using ReMe library.

文件概述
========
ReMeLongTermMemoryBase 是所有 ReMe 系长期记忆实现的基类，负责：
1. 与 reme-ai 库建立连接（初始化 ReMeApp）；
2. 从 AgentScope 模型中提取 API 凭据并转换为 ReMe 格式；
3. 通过 async with 管理 ReMeApp 的生命周期（上下文管理器）。

ReMeApp 是什么
==============
ReMe（Retrieval-enhanced Memory）是 ModelScope 开源的智能体记忆框架，
提供结构化的记忆管理能力。ReMeApp 是其核心应用对象，封装了以下功能：
- 个人记忆（Personal Memory）：存储用户偏好/个人信息
- 工具记忆（Tool Memory）：存储工具使用经验/最佳实践
- 任务记忆（Task Memory）：存储任务执行轨迹/经验教训
- 语义向量检索（Embedding-based Retrieval）

支持的模型提供商
================
- DashScope（阿里云）：通过 DashScopeChatModel / DashScopeTextEmbedding
- OpenAI：通过 OpenAIChatModel / OpenAITextEmbedding

模型凭据提取逻辑
================
DashScope：使用固定 endpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1"
OpenAI：从 model.client.base_url 和 model.client.api_key 动态提取

ReMeApp 的 config_args 参数
============================
通过 config_args（list of "key=value" 字符串）覆盖 ReMe 配置：
    - "llm.default.model_name=qwen-max"
    - "embedding_model.default.model_name=text-embedding-v3"
    - "embedding_model.default.params={\"dimensions\": 1024}"

生命周期管理
============
ReMe 的底层依赖异步资源（连接池/数据库连接等），必须通过 async with 管理：
    async with memory:        # __aenter__: 启动 ReMeApp 上下文
        await memory.record(...)
        await memory.retrieve(...)
    # __aexit__: 自动清理 ReMeApp 资源

_app_started 标志用于防止未进入 async with 时调用操作方法。

This module provides a base class for long-term memory implementations
that integrate with the ReMe library. ReMe enables agents to maintain
persistent, searchable memories across sessions and contexts.

The module handles the integration between AgentScope's memory system and
the ReMe library, including:
- Model configuration and API credential management
- Context lifecycle management (async context managers)
- Graceful handling of missing dependencies
- Error handling with helpful installation instructions

Key Features:
- Supports both DashScope and OpenAI model providers
- Automatic extraction of API credentials and endpoints
- Flexible configuration via config files or kwargs
- Safe fallback behavior when reme_ai is not installed

Dependencies:
    The ReMe library is an optional dependency that must be installed:

        .. code-block:: bash

            pip install reme-ai
    For more information, visit: https://github.com/modelscope/reMe

Subclasses:
    This base class is extended by specific memory type implementations:
    - ReMeToolLongTermMemory: For tool execution patterns and guidelines
    - ReMeTaskLongTermMemory: For task execution experiences and learnings
    - ReMePersonalLongTermMemory: For user preferences and personal information

Example:
    .. code-block:: python

        from agentscope.models import OpenAIChatModel
        from agentscope.embedding import OpenAITextEmbedding
        from agentscope.memory._reme import ReMeToolLongTermMemory

        # Initialize models
        model = OpenAIChatModel(model_name="gpt-4", api_key="...")
        embedding = OpenAITextEmbedding(
            model_name="text-embedding-3-small", api_key="...")

        # Create memory instance
        memory = ReMeToolLongTermMemory(
            agent_name="my_agent",
            user_name="user_123",
            model=model,
            embedding_model=embedding
        )

        # Use memory in async context
        async with memory:
            # Record tool execution
            await memory.record_to_memory(
                thinking="This tool worked well for data processing",
                content=['{"tool_name": "process_data", "success": true, ...}']
            )

            # Retrieve tool guidelines
            result = await memory.retrieve_from_memory(
                keywords=["process_data"]
            )

"""
from abc import ABCMeta
from typing import Any

from .._long_term_memory_base import LongTermMemoryBase
from ....embedding import DashScopeTextEmbedding, OpenAITextEmbedding
from ....model import DashScopeChatModel, OpenAIChatModel


class ReMeLongTermMemoryBase(LongTermMemoryBase, metaclass=ABCMeta):
    """Base class for ReMe-based long-term memory implementations.

    This class provides the foundation for integrating AgentScope with the ReMe
    library, enabling agents to maintain and retrieve long-term memories across
    different contexts.

    The ReMe library must be installed separately:
        pip install reme-ai

    If the library is not installed, a warning will be issued during
    initialization,
    and runtime errors with installation instructions will be raised
    when attempting
    to use memory operations.
    """

    def __init__(
        self,
        agent_name: str | None = None,
        user_name: str | None = None,
        run_name: str | None = None,
        model: DashScopeChatModel | OpenAIChatModel | None = None,
        embedding_model: (
            DashScopeTextEmbedding | OpenAITextEmbedding | None
        ) = None,
        reme_config_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the ReMe-based long-term memory.

        This constructor sets up the connection to the ReMe
        library and configures
        the necessary models for memory operations. The ReMe app
        will be initialized
        with the provided model configurations.

        Args:
            agent_name (`str | None`, optional):
                Name identifier for the agent. Used for organizing
                memories by agent.
            user_name (`str | None`, optional):
                Unique identifier for the user or workspace. This maps
                to workspace_id in ReMe and helps isolate memories across
                different users/workspaces.
            run_name (`str | None`, optional):
                Name identifier for the current execution run or session.
            model (`DashScopeChatModel | OpenAIChatModel | None`, optional):
                The chat model to use for memory operations. The model's
                API credentials and endpoint will be extracted and
                passed to ReMe.
            embedding_model (`DashScopeTextEmbedding | OpenAITextEmbedding | \
            None`, optional):
                The embedding model to use for semantic memory retrieval.
                The model's API credentials and endpoint will be
                extracted and passed to ReMe.
            reme_config_path (`str | None`, optional):
                Path to a custom ReMe configuration file. If not provided, ReMe
                will use its default configuration.
            **kwargs (`Any`):
                Additional keyword arguments to pass to the
                ReMeApp constructor.
                These can include custom ReMe configuration parameters.

        Raises:
            `ValueError`:
                If the provided model is not a DashScopeChatModel or
                OpenAIChatModel, or if the embedding_model is not a
                DashScopeTextEmbedding or OpenAITextEmbedding.

        Note:
            If the reme_ai library is not installed, a warning will be
            issued and self.app will be set to None. Subsequent memory
            operations will raise RuntimeError with installation
            instructions.

        Example:
            .. code-block:: python

                from agentscope.models import OpenAIChatModel
                from agentscope.embedding import OpenAITextEmbedding
                from agentscope.memory._reme import ReMeToolLongTermMemory

                # Initialize models
                model = OpenAIChatModel(
                    model_name="gpt-4",
                    api_key="your-api-key"
                )
                embedding = OpenAITextEmbedding(
                    model_name="text-embedding-3-small",
                    api_key="your-api-key"
                )

                # Create memory instance
                memory = ReMeToolLongTermMemory(
                    agent_name="my_agent",
                    user_name="user_123",
                    run_name="session_001",
                    model=model,
                    embedding_model=embedding
                )

                # Use with async context manager
                async with memory:
                    # Memory operations...
                    pass

        """
        super().__init__()

        # 存储 agent 和工作区标识符，用于记忆组织和隔离
        self.agent_name = agent_name
        # user_name 映射为 ReMe 的 workspace_id，实现多用户记忆隔离
        self.workspace_id = user_name
        self.run_name = run_name

        # 构建 ReMeApp 的 config_args 列表（"key=value" 格式的配置覆盖）
        config_args = []

        # 根据 LLM 模型类型提取 API 凭据
        # DashScope 使用固定 endpoint，OpenAI 可以自定义 base_url
        if isinstance(model, DashScopeChatModel):
            llm_api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            llm_api_key = model.api_key

        elif isinstance(model, OpenAIChatModel):
            llm_api_base = str(getattr(model.client, "base_url", None))
            llm_api_key = str(getattr(model.client, "api_key", None))

        else:
            raise ValueError(
                f"model must be a DashScopeChatModel or "
                f"OpenAIChatModel instance. "
                f"Got {type(model).__name__} instead.",
            )

        # 提取模型名称并添加到 config_args
        llm_model_name = model.model_name

        if llm_model_name:
            config_args.append(f"llm.default.model_name={llm_model_name}")

        # 根据 Embedding 模型类型提取 API 凭据
        if isinstance(embedding_model, DashScopeTextEmbedding):
            embedding_api_base = (
                "https://dashscope.aliyuncs.com/compatible-mode/v1"
            )
            embedding_api_key = embedding_model.api_key

        elif isinstance(embedding_model, OpenAITextEmbedding):
            embedding_api_base = str(
                getattr(embedding_model.client, "base_url", None),
            )
            embedding_api_key = str(
                getattr(embedding_model.client, "api_key", None),
            )

        else:
            raise ValueError(
                "embedding_model must be a DashScopeTextEmbedding or "
                "OpenAITextEmbedding instance. "
                f"Got {type(embedding_model).__name__} instead.",
            )

        # 提取 Embedding 模型名和维度参数
        embedding_model_name = embedding_model.model_name

        if embedding_model_name:
            config_args.append(
                f"embedding_model.default.model_name={embedding_model_name}",
            )

        dimensions = embedding_model.dimensions
        config_args.append(
            f'embedding_model.default.params={{"dimensions": {dimensions}}}',
        )

        # 尝试导入并初始化 reme_ai
        # 若未安装，直接抛出 ImportError 并给出安装指引
        try:
            from reme_ai import ReMeApp
        except ImportError as e:
            raise ImportError(
                "The 'reme_ai' library is required for ReMe-based "
                "long-term memory. Please install it by `pip install reme-ai`,"
                "and visit: https://github.com/modelscope/reMe for more "
                "information.",
            ) from e

        # 用提取到的所有配置初始化 ReMeApp
        self.app = ReMeApp(
            *config_args,  # 以位置参数形式传入配置覆盖
            llm_api_key=llm_api_key,
            llm_api_base=llm_api_base,
            embedding_api_key=embedding_api_key,
            embedding_api_base=embedding_api_base,
            config_path=reme_config_path,  # 自定义配置文件路径（可选）
            **kwargs,  # 其他 ReMe 特定配置
        )

        # 标记 ReMeApp 上下文是否已通过 __aenter__ 启动
        # 子类的操作方法会检查此标志，防止未初始化时调用
        self._app_started = False

    async def __aenter__(self) -> "ReMeLongTermMemoryBase":
        """Async context manager entry point.

        This method is called when entering an async context
        (using 'async with'). It initializes the ReMe app context if
        available, enabling memory operations within the context block.

        Returns:
            `ReMeLongTermMemoryBase`:
                The memory instance itself, allowing it to be used in
                the context.

        Example:
            .. code-block:: python

                memory = ReMeToolLongTermMemory(
                    agent_name="my_agent",
                    model=model,
                    embedding_model=embedding
                )

                async with memory:
                    # Memory operations can be performed here
                    await memory.record_to_memory(
                        thinking="Recording tool usage",
                        content=[...]
                    )

        """
        if self.app is not None:
            await self.app.__aenter__()
            self._app_started = True
        return self

    async def __aexit__(
        self,
        exc_type: Any = None,
        exc_val: Any = None,
        exc_tb: Any = None,
    ) -> None:
        """Async context manager exit point.

        This method is called when exiting an async context (at the end
        of 'async with' block or when an exception occurs). It properly
        cleans up the ReMe app context and resources.

        Args:
            exc_type (`Any`):
                The type of exception that occurred, if any. None if no
                exception.
            exc_val (`Any`):
                The exception instance that occurred, if any. None if no
                exception.
            exc_tb (`Any`):
                The traceback object for the exception, if any. None if
                no exception.

        .. note:: This method will gracefully handle the case where self.app
         is None (reme_ai not installed) by skipping the cleanup but still
         marking the app as stopped. It will also always set _app_started
         to False, ensuring the memory state is properly reset.

        Example:
            .. code-block:: python

                async with memory:
                    try:
                        # Memory operations
                        await memory.record_to_memory(...)
                    except Exception as e:
                        # __aexit__ will be called even if an exception occurs
                        print(f"Error: {e}")
                # __aexit__ has been called and resources are cleaned up

        """
        if self.app is not None:
            await self.app.__aexit__(exc_type, exc_val, exc_tb)
        self._app_started = False
