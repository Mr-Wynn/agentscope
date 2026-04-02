# -*- coding: utf-8 -*-
"""The user input related classes."""

import json.decoder  # 用于捕获 json5.loads 的 JSONDecodeError（结构化输入解析）
import time  # 用于重连等待、终端输入验证失败后的短暂 sleep
from abc import abstractmethod  # 定义抽象基类接口
from dataclasses import dataclass  # 定义轻量数据结构（UserInputData）
from queue import Queue  # 线程队列：用于 studio websocket 回调线程/主线程间传递输入
from threading import Event  # 线程事件：用于等待某个 request_id 的输入到达
from typing import Any, Type, List  # 类型注解

import jsonschema  # 用于在终端输入模式下校验 structured_input 是否满足 schema
import requests  # HTTP 请求：向 Studio 后端发起“请求用户输入”的 POST
import shortuuid  # 生成 request_id（一次用户输入请求的唯一 id）
import socketio  # Socket.IO 客户端：与 Studio 建立 websocket 连接接收用户输入事件
from pydantic import BaseModel  # structured_model 使用 pydantic BaseModel 定义结构化输入格式
import json5  # 支持更宽松的 JSON 解析（例如直接输入数字/列表/对象）

from .. import _config  # 项目配置：用于打印 studio 中项目路径等信息
from .._logging import logger  # 日志
from ..message import (  # 多模态输入块类型
    TextBlock,
    VideoBlock,
    AudioBlock,
    ImageBlock,
)


@dataclass
class UserInputData:
    """The user input data."""

    blocks_input: List[TextBlock | ImageBlock | AudioBlock | VideoBlock] = None
    """The text input from the user"""  # 注意：字段名 blocks_input，支持 text/image/audio/video 混合输入

    structured_input: dict[str, Any] | None = None
    """The structured input from the user"""  # 结构化输入：用于工具调用参数/表单输入等场景


class UserInputBase:
    """The base class used to handle the user input from different sources."""

    @abstractmethod
    async def __call__(
        self,
        agent_id: str,
        agent_name: str,
        *args: Any,
        structured_model: Type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> UserInputData:
        """The user input method, which returns the user input and the
        required structured data.

        Args:
            agent_id (`str`):
                The agent identifier.
            agent_name (`str`):
                The agent name.
            structured_model (`Type[BaseModel] | None`, optional):
                A base model class that defines the structured input format.

        Returns:
            `UserInputData`:
                The user input data.
        """
        # 抽象接口：不同来源（终端、Studio、未来可能的 Web/GUI）统一返回 UserInputData
        # - blocks_input：多模态块列表
        # - structured_input：结构化数据 dict 或 None


class TerminalUserInput(UserInputBase):
    """The terminal user input."""

    def __init__(self, input_hint: str = "User Input: ") -> None:
        """Initialize the terminal user input with a hint."""
        self.input_hint = input_hint  # 提示符，例如 "User Input: "

    async def __call__(
        self,
        agent_id: str,
        agent_name: str,
        *args: Any,
        structured_model: Type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> UserInputData:
        """Handle the user input from the terminal.

        Args:
            agent_id (`str`):
                The agent identifier.
            agent_name (`str`):
                The agent name.
            structured_model (`Type[BaseModel] | None`, optional):
                A base model class that defines the structured input format.

        Returns:
            `UserInputData`:
                The user input data.
        """

        # 读取终端输入，并强制进行 utf-8 清洗，避免终端编码问题导致异常
        text_input = (
            input(self.input_hint)
            .encode("utf-8", errors="ignore")
            .decode("utf-8")
        )

        structured_input = None  # 默认无结构化输入
        if structured_model is not None:  # 若调用方传入了结构化模型，则进入结构化问答
            structured_input = {}

            # pydantic model -> JSON Schema，用于决定要问哪些字段、哪些必填、以及类型校验
            json_schema = structured_model.model_json_schema()
            required = json_schema.get("required", [])  # schema 中 required 字段列表
            print("Structured input (press Enter to skip for optional):)")

            # 遍历 schema properties，逐字段在终端询问用户
            for key, item in json_schema.get("properties").items():
                requirements = {**item}  # 复制一份用于展示
                requirements.pop("title")  # title 对用户意义不大，去掉

                while True:  # 对每个字段循环直到用户输入通过校验
                    res = input(f"\t{key} ({requirements}): ")

                    # 允许对“非必填字段”按 Enter 跳过
                    if res == "":
                        if key in required:
                            print(f"Key {key} is required.")
                            continue

                        # 可选字段：若 schema 有 default，用 default；否则 None
                        res = item.get("default", None)

                    # 对 integer 做一次 json5 解析
                    # 目的：让用户可以输入 "1" 或 "0x10" 或 "1_000" 等 json5 支持的数字格式
                    if item.get("type").lower() == "integer":
                        try:
                            res = json5.loads(res)
                        except json.decoder.JSONDecodeError as e:
                            print(
                                "\033[31mInvalid input with error:\n"
                                "```\n"
                                f"{e}\n"
                                "```\033[0m",
                            )
                            continue

                    # 使用 jsonschema.validate 对输入进行校验
                    try:
                        jsonschema.validate(res, item)
                        structured_input[key] = res  # 校验通过则写入结果
                        break
                    except jsonschema.ValidationError as e:
                        print(
                            f"\033[31mValidation error:\n```\n{e}\n```\033[0m",
                        )
                        time.sleep(0.5)  # 避免终端刷屏太快，给用户一点反馈时间

        # 终端输入只产生 text block（多模态输入在终端模式下暂不支持）
        return UserInputData(
            blocks_input=[TextBlock(type="text", text=text_input)],
            structured_input=structured_input,
        )


class StudioUserInput(UserInputBase):
    """The class that host the user input on the AgentScope Studio."""

    _websocket_namespace: str = "/python"  # Studio 与 Python 端通信使用的 socket.io namespace

    def __init__(
        self,
        studio_url: str,
        run_id: str,
        max_retries: int = 3,
        reconnect_attempts: int = 3,
        reconnection_delay: int = 1,
        reconnection_delay_max: int = 5,
    ) -> None:
        """Initialize the StudioUserInput object.

        Args:
            studio_url (`str`):
                The URL of the AgentScope Studio.
            run_id (`str`):
                The current run identity.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries to get user input.
        """
        self._is_connected = False  # 当前是否已连接 socket.io
        self._is_reconnecting = False  # 是否处于重连流程中

        self.studio_url = studio_url  # Studio 入口，例如 http://localhost:xxxx
        self.run_id = run_id  # 当前运行 id，用于让 Studio 将输入路由到正确的 python run
        self.max_retries = max_retries  # 请求用户输入的 HTTP 重试次数

        # Init Websocket
        # 创建 socket.io 客户端：开启自动重连，并配置重连参数
        self.sio = socketio.Client(
            reconnection=True,
            reconnection_attempts=reconnect_attempts,
            reconnection_delay=reconnection_delay,
            reconnection_delay_max=reconnection_delay_max,
        )
        self.input_queues = {}  # request_id -> Queue(UserInputData)
        self.input_events = {}  # request_id -> Event，用于等待输入到达

        # -------------------------
        # socket.io 事件处理函数
        # -------------------------
        @self.sio.on("connect", namespace=self._websocket_namespace)
        def on_connect() -> None:
            self._is_connected = True
            logger.info(
                'Connected to AgentScope Studio at "%s" with '
                'run name "%s".',
                self.studio_url,
                run_id,
            )
            logger.info(
                "View the run at: %s/projects/%s",
                self.studio_url,
                _config.project,
            )

        @self.sio.on("disconnect", namespace=self._websocket_namespace)
        def on_disconnect() -> None:
            self._is_connected = False
            logger.info(
                "Disconnected from AgentScope Studio at %s",
                self.studio_url,
            )

        @self.sio.on("reconnect", namespace=self._websocket_namespace)
        def on_reconnect(attempt_number: int) -> None:
            # 重连成功
            self._is_connected = True
            self._is_reconnecting = False
            logger.info(
                "Reconnected to AgentScope Studio at %s with run_id %s after "
                "%d attempts",
                self.studio_url,
                self.run_id,
                attempt_number,
            )

        @self.sio.on("reconnect_attempt", namespace=self._websocket_namespace)
        def on_reconnect_attempt(attempt_number: int) -> None:
            # 开始尝试重连
            self._is_reconnecting = True
            logger.info(
                "Attempting to reconnect to AgentScope Studio at %s "
                "(attempt %d)",
                self.studio_url,
                attempt_number,
            )

        @self.sio.on("reconnect_failed", namespace=self._websocket_namespace)
        def on_reconnect_failed() -> None:
            # 重连失败（达到最大次数）
            self._is_reconnecting = False
            logger.error(
                "Failed to reconnect to AgentScope Studio at %s",
                self.studio_url,
            )

        @self.sio.on("reconnect_error", namespace=self._websocket_namespace)
        def on_reconnect_error(error: Any) -> None:
            # 重连过程中发生错误
            logger.error(
                "Error while reconnecting to AgentScope Studio at %s: %s",
                self.studio_url,
                str(error),
            )

        # The AgentScope Studio backend send the "sendUserInput" event to
        # the current python run
        # 这里是关键：Studio 通过 websocket 推送用户输入到 Python 端
        @self.sio.on("forwardUserInput", namespace=self._websocket_namespace)
        def receive_user_input(
            request_id: str,  # 对应某次 requestUserInput 的 requestId
            blocks_input: List[
                TextBlock | ImageBlock | AudioBlock | VideoBlock
            ],  # 多模态块列表
            structured_input: dict[str, Any],  # 结构化输入 dict
        ) -> None:
            # 将输入投递到对应 request_id 的队列，并触发 event 唤醒等待方
            if request_id in self.input_queues:
                self.input_queues[request_id].put(
                    UserInputData(
                        blocks_input=blocks_input,
                        structured_input=structured_input,
                    ),
                )
                self.input_events[request_id].set()  # 标记输入已到达

        # 发起 socket.io 连接
        try:
            self.sio.connect(
                f"{self.studio_url}",
                namespaces=["/python"],
                auth={"run_id": self.run_id},  # 通过 auth 传 run_id，让后端识别当前 run
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to connect to AgentScope Studio at {self.studio_url}",
            ) from e

    def _ensure_connected(
        self,
        timeout: float = 30.0,
        check_interval: float = 5.0,
    ) -> None:
        """Ensure the connection is established or wait for reconnection.

        Args:
            timeout (`float`):
                Maximum time to wait for reconnection in seconds. Defaults
                to 30.0.
            check_interval (`float`):
                Interval between connection checks in seconds. Defaults to 1.0.

        Raises:
            `RuntimeError`:
                If connection cannot be established within timeout.
        """
        # 已连接直接返回
        if self._is_connected:
            return

        # 若正在重连，则在 timeout 内等待重连完成
        if self._is_reconnecting:
            start_time = time.time()
            while self._is_reconnecting:
                # Check timeout
                elapsed_time = time.time() - start_time
                if elapsed_time > timeout:
                    raise RuntimeError(
                        f"Reconnection timeout after {elapsed_time} seconds",
                    )

                # Log status
                logger.info(
                    "Waiting for reconnection... (%.1fs / %.1fs)",
                    elapsed_time,
                    timeout,
                )

                # Wait for next check
                time.sleep(check_interval)

            # After reconnection attempt completed, check final status
            if self._is_connected:
                return

        # Not connected and not reconnecting
        raise RuntimeError(
            f"Not connected to AgentScope Studio at {self.studio_url}.",
        )

    async def __call__(  # type: ignore[override]
        self,
        agent_id: str,
        agent_name: str,
        *args: Any,
        structured_model: Type[BaseModel] | None = None,
    ) -> UserInputData:
        """Get the user input from AgentScope Studio.

        Args:
            agent_id (`str`):
                The identity of the agent.
            agent_name (`str`):
                The name of the agent.
            structured_model (`Type[BaseModel] | None`, optional):
                The base model class of the structured input.

        Raises:
            `RuntimeError`:
                Failed to get user input from AgentScope Studio.

        Returns:
            `UserInputData`:
                The user input.
        """
        # 确保 websocket 已连接或已重连完成
        self._ensure_connected()

        request_id = shortuuid.uuid()  # 本次请求用户输入的唯一 request_id

        # 为本次 request_id 创建队列与事件
        self.input_queues[request_id] = Queue()
        self.input_events[request_id] = Event()

        # structured_model=None 表示不需要结构化输入；否则把 schema 传给 Studio 前端渲染表单
        if structured_model is None:
            structured_input = None
        else:
            structured_input = structured_model.model_json_schema()

        # 通过 HTTP 通知 Studio 后端：请向用户请求输入
        # Studio 前端拿到请求后会弹出输入框/表单
        # 用户提交后，Studio 后端会通过 websocket（forwardUserInput）把输入推回本地 python run
        n_retry = 0
        while True:
            try:
                response = requests.post(
                    f"{self.studio_url}/trpc/requestUserInput",
                    json={
                        "requestId": request_id,
                        "runId": self.run_id,
                        "agentId": agent_id,
                        "agentName": agent_name,
                        "structuredInput": structured_input,
                    },
                )
                response.raise_for_status()  # 非 2xx 会抛异常
                break
            except Exception as e:
                if n_retry < self.max_retries:
                    n_retry += 1
                    continue

                raise RuntimeError(
                    "Failed to get user input from AgentScope Studio",
                ) from e

        try:
            # 阻塞等待 websocket 回调把输入投递到队列，并 set Event
            self.input_events[request_id].wait()
            response_data = self.input_queues[request_id].get()
            return response_data

        finally:
            # 无论成功或异常，清理 request_id 对应的资源，防止泄漏
            self.input_queues.pop(request_id, None)
            self.input_events.pop(request_id, None)

    def __del__(self) -> None:
        """Cleanup socket connection when object it destroyed"""
        # 析构函数：对象销毁时断开 socket.io 连接
        # 注意：__del__ 的调用时机不完全可靠（取决于 GC），但作为兜底清理是合理的
        try:
            self.sio.disconnect()
        except Exception as e:
            logger.error(
                "Failed to disconnect from AgentScope Studio at %s: %s",
                self.studio_url,
                str(e),
            )


# =============================================================================
# 关键调用链路说明（中文注释，便于理解 StudioUserInput 的工作方式）
# =============================================================================
#
# 【1】终端输入（TerminalUserInput）调用链
# -------------------------------------
# 外部调用：
#   user_input = TerminalUserInput()
#   data = await user_input(agent_id, agent_name, structured_model=SomeModel)
#
# 流程：
#   - 先 input() 读一行文本 -> TextBlock
#   - 如果传 structured_model：
#       - structured_model.model_json_schema() 获取 schema
#       - 按 properties 逐字段询问
#       - 用 jsonschema.validate 校验输入
#       - 最终组装 structured_input dict
#   - 返回 UserInputData(blocks_input=[TextBlock(...)], structured_input=...)
#
# 【2】Studio 输入（StudioUserInput）调用链（关键）
# -----------------------------------------------
# 外部调用：
#   user_input = StudioUserInput(studio_url, run_id)
#   data = await user_input(agent_id, agent_name, structured_model=SomeModel)
#
# 流程（分两条通道）：
#   A. HTTP 请求通道（触发前端弹窗/表单）
#     1) 生成 request_id
#     2) POST {studio_url}/trpc/requestUserInput
#        - 携带 requestId/runId/agentId/agentName/structuredInput(schema)
#     3) Studio 前端收到后展示输入 UI
#
#   B. WebSocket 回传通道（把用户输入送回 Python）
#     4) 用户提交后，Studio 后端通过 socket.io 事件 "forwardUserInput" 推送：
#        (request_id, blocks_input, structured_input)
#     5) receive_user_input 回调：
#        - 把 UserInputData 放入 input_queues[request_id]
#        - set input_events[request_id]
#     6) __call__ 中 wait() 被唤醒，get() 取出数据并返回
#
# 设计要点：
# - request_id 把“某次输入请求”和“某次输入回传”关联起来
# - Queue/Event 解决“socketio 回调线程”与“async 调用方协程”的同步问题
# =============================================================================
