# -*- coding: utf-8 -*-
"""The agent base class in agentscope."""
import asyncio  # 异步事件循环：用于协程执行、任务取消（interrupt）、队列等
import io  # 用于把 bytes 包装为类文件对象（例如 wave.open(io.BytesIO(...))）
import json  # 用于打印 tool block 等结构化内容（json.dumps）
import os  # 用于读取环境变量控制是否禁用控制台输出
from asyncio import Task, Queue  # Task：保存当前 reply 任务以便取消；Queue：流式输出队列
from collections import OrderedDict  # hook 使用 OrderedDict 保证执行顺序稳定
from copy import deepcopy  # 深拷贝：避免消息/参数在队列或 hook 链路中被修改
from typing import Callable, Any  # 类型注解
import base64  # base64 音频流解码
import shortuuid  # 生成 agent.id 和每次 reply 的 reply_id
import numpy as np  # 音频播放时把 PCM bytes 转成 numpy array
from typing_extensions import deprecated  # 标记废弃方法（向下兼容）

from ._agent_meta import _AgentMeta  # 元类：在类创建阶段把 reply/observe/print 自动包裹 hook
from .._logging import logger  # 项目统一 logger
from ..module import StateModule  # 状态基类：提供 state_dict/load_state_dict（持久化 agent 状态）
from ..message import (  # Msg 与各种内容块类型
    Msg,
    AudioBlock,
    ToolUseBlock,
    ToolResultBlock,
    ImageBlock,
    VideoBlock,
)
from ..types import AgentHookTypes  # hook 类型（如 pre_reply/post_reply 等）


class AgentBase(StateModule, metaclass=_AgentMeta):
    """Base class for asynchronous agents."""

    id: str
    """The agent's unique identifier, generated using shortuuid."""

    # 支持的 hook 类型枚举。注意：hook 的触发由 _AgentMeta 自动织入到方法中。
    supported_hook_types: list[str] = [
        "pre_reply",
        "post_reply",
        "pre_print",
        "post_print",
        "pre_observe",
        "post_observe",
    ]
    """Supported hook types for the agent base class."""

    # -------------------------
    # 类级（class-level）hooks：影响该类的所有实例
    # -------------------------
    _class_pre_reply_hooks: dict[
        str,
        Callable[
            [
                "AgentBase",  # self
                dict[str, Any],  # kwargs
            ],
            dict[str, Any] | None,  # 返回修改后的 kwargs；返回 None 表示不改
        ],
    ] = OrderedDict()
    """The class-level hook functions that will be called before the reply
    function, taking `self` object, the input arguments as input, and
    generating the modified arguments (if needed). Then input arguments of the
    reply function will be re-organized into a keyword arguments dictionary.
    If the one hook returns a new dictionary, the modified arguments will be
    passed to the next hook or the original reply function."""

    _class_post_reply_hooks: dict[
        str,
        Callable[
            [
                "AgentBase",  # self
                dict[str, Any],  # kwargs
                Msg,  # output, the output message
            ],
            Msg | None,  # 返回新 Msg 表示替换输出；返回 None 表示保留原输出
        ],
    ] = OrderedDict()
    """The class-level hook functions that will be called after the reply
    function, which takes the `self` object and deep copied
    positional and keyword arguments (args and kwargs), and the output message
    as input. If the hook returns a message, the new message will be passed
    to the next hook or the original reply function. Otherwise, the original
    output will be passed instead."""

    _class_pre_print_hooks: dict[
        str,
        Callable[
            [
                "AgentBase",  # self
                dict[str, Any],  # kwargs
            ],
            dict[str, Any] | None,
        ],
    ] = OrderedDict()
    """The class-level hook functions that will be called before printing,
    which takes the `self` object, a deep copied arguments dictionary as input,
    and output the modified arguments (if needed). """

    _class_post_print_hooks: dict[
        str,
        Callable[
            [
                "AgentBase",  # self
                dict[str, Any],  # kwargs
                Any,  # output, `None` if no output
            ],
            Any,
        ],
    ] = OrderedDict()
    """The class-level hook functions that will be called after the speak
    function, which takes the `self` object as input."""

    _class_pre_observe_hooks: dict[
        str,
        Callable[
            [
                "AgentBase",  # self
                dict[str, Any],  # kwargs
            ],
            dict[str, Any] | None,
        ],
    ] = OrderedDict()
    """The class-level hook functions that will be called before the observe
    function, which takes the `self` object and a deep copied input
    arguments dictionary as input. To change the input arguments, the hook
    function needs to output the modified arguments dictionary, which will be
    used as the input of the next hook function or the original observe
    function."""

    _class_post_observe_hooks: dict[
        str,
        Callable[
            [
                "AgentBase",  # self
                dict[str, Any],  # kwargs
                None,  # observe 通常无返回值
            ],
            None,
        ],
    ] = OrderedDict()
    """The class-level hook functions that will be called after the observe
    function, which takes the `self` object as input."""

    def __init__(self) -> None:
        """Initialize the agent."""
        super().__init__()  # 重要：初始化 StateModule（模块追踪/状态序列化）

        self.id = shortuuid.uuid()  # agent 唯一 id

        # 当前 reply 执行任务（用于 interrupt 取消）；以及本次 reply 的唯一 id
        self._reply_task: Task | None = None
        self._reply_id: str | None = None

        # -------------------------
        # 实例级（instance-level）hooks：仅对当前实例生效
        # -------------------------
        self._instance_pre_print_hooks = OrderedDict()
        self._instance_post_print_hooks = OrderedDict()

        self._instance_pre_reply_hooks = OrderedDict()
        self._instance_post_reply_hooks = OrderedDict()

        self._instance_pre_observe_hooks = OrderedDict()
        self._instance_post_observe_hooks = OrderedDict()

        # 流式输出缓存：按 msg_id 保存已经输出过的“前缀”，用于增量打印/增量音频播放
        # 结构示例：
        #   self._stream_prefix[msg_id] = {
        #       "text": "已打印的文本前缀",
        #       "audio": (player, "已播放的base64前缀"),
        #   }
        self._stream_prefix = {}

        # 广播订阅者：reply 结束后会把消息广播给订阅者（subscriber.observe）
        # key: msghub_name（某个 MsgHub 的标识）
        # value: 订阅者 agent 列表
        self._subscribers: dict[str, list[AgentBase]] = {}

        # 控制台输出开关：用于生产环境关闭 print，避免污染日志
        self._disable_console_output: bool = (
            os.getenv(
                "AGENTSCOPE_DISABLE_CONSOLE_OUTPUT",
                "false",
            ).lower()
            == "true"
        )

        # 流式消息队列：用于把 print 的消息输出到队列，外部可消费该队列实现“流式 UI”
        self._disable_msg_queue: bool = True
        self.msg_queue = None

    # -------------------------
    # 需要子类实现的核心接口
    # -------------------------
    async def observe(self, msg: Msg | list[Msg] | None) -> None:
        """Receive the given message(s) without generating a reply.

        Args:
            msg (`Msg | list[Msg] | None`):
                The message(s) to be observed.
        """
        # observe 语义：只接收消息更新内部状态，不在这里产生回复。
        # 多 agent 协作时，broadcast 会调用其他 agent 的 observe。
        raise NotImplementedError(
            f"The observe function is not implemented in"
            f" {self.__class__.__name__} class.",
        )

    async def reply(self, *args: Any, **kwargs: Any) -> Msg:
        """The main logic of the agent, which generates a reply based on the
        current state and input arguments."""
        # reply 语义：根据输入与内部状态生成 Msg。
        # 实际执行时会被 _AgentMeta 包裹，自动触发 pre_reply/post_reply hooks。
        raise NotImplementedError(
            "The reply function is not implemented in "
            f"{self.__class__.__name__} class.",
        )

    # -------------------------
    # 打印/输出：支持控制台打印 + 队列流式导出 + 多模态（音频）
    # -------------------------
    async def print(
        self,
        msg: Msg,
        last: bool = True,
        speech: AudioBlock | list[AudioBlock] | None = None,
    ) -> None:
        """The function to display the message.

        Args:
            msg (`Msg`):
                The message object to be printed.
            last (`bool`, defaults to `True`):
                Whether this is the last one in streaming messages. For
                non-streaming message, this should always be `True`.
            speech (`AudioBlock | list[AudioBlock] | None`, optional):
                The audio content block(s) to be played along with the
                message.
        """
        # 如果开启了 msg_queue，则把消息写入队列，让外部消费（例如前端/CLI 流式展示）
        if not self._disable_msg_queue:
            await self.msg_queue.put((deepcopy(msg), last, speech))  # 深拷贝避免后续修改影响消费者
            # 主动让出事件循环，避免生产者长时间占用 loop
            await asyncio.sleep(0)

        # 如果禁用了控制台输出，则不往 stdout 打印（但队列仍可用）
        if self._disable_console_output:
            return

        # 收集 text/thinking 块，合并后做“增量打印”
        thinking_and_text_to_print = []

        # Msg 内容可能是多块（text/thinking/tool_use/tool_result/image/video/audio）
        for block in msg.get_content_blocks():
            if block["type"] == "text":
                # text 块：增量打印
                self._print_text_block(
                    msg.id,
                    name_prefix=msg.name,
                    text_content=block["text"],
                    thinking_and_text_to_print=thinking_and_text_to_print,
                )

            elif block["type"] == "thinking":
                # thinking 块：仍可打印到控制台（用于开发调试），但广播给别的 agent 时会被剥离
                self._print_text_block(
                    msg.id,
                    name_prefix=f"{msg.name}(thinking)",
                    text_content=block["thinking"],
                    thinking_and_text_to_print=thinking_and_text_to_print,
                )

            elif last:
                # 非 text/thinking 的块通常只在 last=True 时打印一次，避免流式过程中反复刷屏
                self._print_last_block(block, msg)

        # 如果有 speech（音频块），则播放
        if isinstance(speech, list):
            for audio_block in speech:
                self._process_audio_block(msg.id, audio_block)
        elif isinstance(speech, dict):
            self._process_audio_block(msg.id, speech)

        # 流式结束时清理缓存资源（音频流/文本前缀）
        if last and msg.id in self._stream_prefix:
            if "audio" in self._stream_prefix[msg.id]:
                player, _ = self._stream_prefix[msg.id]["audio"]
                # 关闭 sounddevice 的 OutputStream
                player.close()
            stream_prefix = self._stream_prefix.pop(msg.id)
            # 如果最后没有换行，则补一个换行，避免命令行提示符粘连
            if "text" in stream_prefix and not stream_prefix["text"].endswith(
                "\n",
            ):
                print()

    def _process_audio_block(
        self,
        msg_id: str,
        audio_block: AudioBlock,
    ) -> None:
        """Process audio block content.

        Args:
            msg_id (`str`):
                The unique identifier of the message
            audio_block (`AudioBlock`):
                The audio content block
        """
        # audio_block 必须包含 source 字段，描述音频来源
        if "source" not in audio_block:
            raise ValueError(
                "The audio block must contain the 'source' field.",
            )

        # 1) 音频来源是 url：下载 wav 并播放
        if audio_block["source"]["type"] == "url":
            import urllib.request  # 运行时导入，避免不使用音频时引入额外依赖
            import wave
            import sounddevice as sd

            url = audio_block["source"]["url"]
            try:
                # 下载音频文件内容
                with urllib.request.urlopen(url) as response:
                    audio_data = response.read()

                # wave 解码 wav 格式
                with wave.open(io.BytesIO(audio_data), "rb") as wf:
                    samplerate = wf.getframerate()
                    n_frames = wf.getnframes()
                    audio_frames = wf.readframes(n_frames)

                    # PCM bytes -> numpy int16
                    audio_np = np.frombuffer(audio_frames, dtype=np.int16)

                    # 播放并阻塞等待播放结束
                    sd.play(audio_np, samplerate)
                    sd.wait()

            except Exception as e:
                # 播放失败不抛出致命异常，记录日志即可
                logger.error(
                    "Failed to play audio from url %s: %s",
                    url,
                    str(e),
                )

        # 2) 音频来源是 base64：支持流式播放（每次仅播放新增部分）
        elif audio_block["source"]["type"] == "base64":
            data = audio_block["source"]["data"]

            # 按 msg_id 初始化缓存
            if msg_id not in self._stream_prefix:
                self._stream_prefix[msg_id] = {}

            audio_prefix = self._stream_prefix[msg_id].get("audio", None)

            import sounddevice as sd

            # 如果已有 player 和已播放前缀，则复用；否则创建新的输出流
            if audio_prefix:
                player, audio_prefix_data = audio_prefix
            else:
                # 注意：这里假设音频采样率 24000、单声道、int16 PCM
                # data 是 base64 编码后的 int16 PCM bytes
                player = sd.OutputStream(
                    samplerate=24000,
                    channels=1,
                    dtype=np.float32,
                    blocksize=1024,
                    latency="low",
                )
                player.start()
                audio_prefix_data = ""

            # 只播放新增部分：data 可能是不断增长的 base64 串
            new_audio_data = data[len(audio_prefix_data) :]
            if new_audio_data:
                # base64 -> bytes -> int16 -> float32（sounddevice 常用 float32）
                audio_bytes = base64.b64decode(new_audio_data)
                audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
                audio_float = audio_np.astype(np.float32) / 32768.0

                # 写入输出流（非阻塞式持续播放）
                player.write(audio_float)

            # 缓存 player 和“已播放的 base64 前缀”，以便下次继续增量播放
            self._stream_prefix[msg_id]["audio"] = (
                player,
                data,
            )

        else:
            # 未支持的 source 类型直接报错
            raise ValueError(
                "Unsupported audio source type: "
                f"{audio_block['source']['type']}",
            )

    def _print_text_block(
        self,
        msg_id: str,
        name_prefix: str,
        text_content: str,
        thinking_and_text_to_print: list[str],
    ) -> None:
        """Print the text block and thinking block content.

        Args:
            msg_id (`str`):
                The unique identifier of the message
            name_prefix (`str`):
                The prefix for the message, e.g. "{name}: " for text block and
                "{name}(thinking): " for thinking block.
            text_content (`str`):
                The textual content to be printed.
            thinking_and_text_to_print (`list[str]`):
                A list of textual content to be printed together. Here we
                gather the text and thinking blocks to print them together.
        """
        # 将当前块追加到待打印列表中，然后合并成一个整体字符串
        thinking_and_text_to_print.append(
            f"{name_prefix}: {text_content}",
        )
        to_print = "\n".join(thinking_and_text_to_print)

        # 初始化 msg_id 对应的前缀缓存
        if msg_id not in self._stream_prefix:
            self._stream_prefix[msg_id] = {}

        text_prefix = self._stream_prefix[msg_id].get("text", "")

        # 增量打印：只输出新增的部分，避免流式多次 print 重复内容
        if len(to_print) > len(text_prefix):
            print(to_print[len(text_prefix) :], end="")

            # 保存当前已打印的文本前缀
            self._stream_prefix[msg_id]["text"] = to_print

    def _print_last_block(
        self,
        block: ToolUseBlock
        | ToolResultBlock
        | ImageBlock
        | VideoBlock
        | AudioBlock,
        msg: Msg,
    ) -> None:
        """Process and print the last content block, and the block type
        is not text, or thinking.

        Args:
            block (`ToolUseBlock | ToolResultBlock | ImageBlock | VideoBlock \
            | AudioBlock`):
                The content block to be printed
            msg (`Msg`):
                The message object
        """
        # 终端环境下直接打印 image/video/audio 的 base64 通常太长，因此这里跳过
        if block.get("type") in ["image", "video", "audio"]:
            return

        # 如果前面已经打印过 text，则这里打印 JSON 前先补换行分隔
        text_prefix = self._stream_prefix.get(msg.id, {}).get("text", "")

        if text_prefix:
            print_newline = "" if text_prefix.endswith("\n") else "\n"
            print(
                f"{print_newline}"
                f"{json.dumps(block, indent=4, ensure_ascii=False)}",
            )
        else:
            # 如果没有打印过文本，就在行首带上名字
            print(
                f"{msg.name}:"
                f" {json.dumps(block, indent=4, ensure_ascii=False)}",
            )

    # -------------------------
    # 统一调用入口：__call__ 包装 reply，处理 interrupt，并在 finally 广播
    # -------------------------
    async def __call__(self, *args: Any, **kwargs: Any) -> Msg:
        """Call the reply function with the given arguments."""
        # 每次调用都生成一个 reply_id，可用于 tracing（例如日志/链路追踪）
        self._reply_id = shortuuid.uuid()

        reply_msg: Msg | None = None
        try:
            # 保存当前 task，interrupt() 会 cancel 它
            self._reply_task = asyncio.current_task()
            reply_msg = await self.reply(*args, **kwargs)  # 实际 reply 会被元类 hook 包裹

        # The interruption is triggered by calling the interrupt method
        except asyncio.CancelledError:
            # 当 interrupt() 调用 cancel 后，这里捕获到取消异常，交给 handle_interrupt 做收尾
            reply_msg = await self.handle_interrupt(*args, **kwargs)

        finally:
            # 无论正常结束还是中断，只要有输出消息，都广播给订阅者（多 agent 协作）
            if reply_msg:
                await self._broadcast_to_subscribers(reply_msg)
            self._reply_task = None  # 清理当前 task 引用

        return reply_msg

    async def _broadcast_to_subscribers(
        self,
        msg: Msg | list[Msg] | None,
    ) -> None:
        """Broadcast the message to all subscribers.

        Thinking blocks are stripped before broadcasting, since they represent
        the agent's internal reasoning and should not be visible to others.
        """
        if msg is None:
            return

        # 广播前剥离 thinking 块，避免泄露内部推理（对外只共享可见内容）
        broadcast_msg = self._strip_thinking_blocks(msg)

        # 对每个 msghub 下的订阅者逐个调用 observe
        for subscribers in self._subscribers.values():
            for subscriber in subscribers:
                await subscriber.observe(broadcast_msg)

    @staticmethod
    def _strip_thinking_blocks(msg: Msg | list[Msg]) -> Msg | list[Msg]:
        """Remove thinking blocks from message(s) before sharing with other
        agents."""
        # 支持输入是单个 Msg 或 Msg 列表
        if isinstance(msg, list):
            return [AgentBase._strip_thinking_blocks_single(m) for m in msg]
        return AgentBase._strip_thinking_blocks_single(msg)

    @staticmethod
    def _strip_thinking_blocks_single(msg: Msg) -> Msg:
        """Remove thinking blocks from a single message."""
        # 如果 content 不是 list（例如简单文本），则无需处理
        if not isinstance(msg.content, list):
            return msg

        # 过滤掉 type == "thinking" 的块
        filtered = [b for b in msg.content if b.get("type") != "thinking"]
        if len(filtered) == len(msg.content):
            # 没有 thinking 块，直接返回原 msg（避免不必要的复制）
            return msg

        # 构造一个新 Msg（保留原 id），避免就地修改原对象
        new_msg = Msg(
            name=msg.name,
            content=filtered,
            role=msg.role,
            metadata=msg.metadata,
            timestamp=msg.timestamp,
            invocation_id=msg.invocation_id,
        )
        new_msg.id = msg.id
        return new_msg

    async def handle_interrupt(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Msg:
        """The post-processing logic when the reply is interrupted by the
        user or something else."""
        # 子类需要实现：当 reply 被 cancel 时如何返回一个合理的 Msg（例如“已停止生成”）
        raise NotImplementedError(
            f"The handle_interrupt function is not implemented in "
            f"{self.__class__.__name__}",
        )

    async def interrupt(self, msg: Msg | list[Msg] | None = None) -> None:
        """Interrupt the current reply process."""
        # 如果当前存在未完成的 reply task，则 cancel 它触发 CancelledError
        if self._reply_task and not self._reply_task.done():
            self._reply_task.cancel(msg)

    # -------------------------
    # hook 管理：实例级 hooks
    # -------------------------
    def register_instance_hook(
        self,
        hook_type: AgentHookTypes,
        hook_name: str,
        hook: Callable,
    ) -> None:
        """Register a hook to the agent instance, which only takes effect
        for the current instance.

        Args:
            hook_type (`str`):
                The type of the hook, indicating where the hook is to be
                triggered.
            hook_name (`str`):
                The name of the hook. If the name is already registered, the
                hook will be overwritten.
            hook (`Callable`):
                The hook function.
        """
        # 防御性检查：必须在 AgentBase 实例上调用
        if not isinstance(self, AgentBase):
            raise TypeError(
                "The register_instance_hook method should be called on an "
                f"instance of AsyncAgentBase, but got {self} of "
                f"type {type(self)}.",
            )
        hooks = getattr(self, f"_instance_{hook_type}_hooks")  # 定位到对应 hook dict
        hooks[hook_name] = hook  # 按名字注册（若重名则覆盖）

    def remove_instance_hook(
        self,
        hook_type: AgentHookTypes,
        hook_name: str,
    ) -> None:
        """Remove an instance-level hook from the agent instance.

        Args:
            hook_type (`AgentHookTypes`):
                The type of the hook, indicating where the hook is to be
                triggered.
            hook_name (`str`):
                The name of the hook to remove.
        """
        if not isinstance(self, AgentBase):
            raise TypeError(
                "The remove_instance_hook method should be called on an "
                f"instance of AsyncAgentBase, but got {self} of "
                f"type {type(self)}.",
            )
        hooks = getattr(self, f"_instance_{hook_type}_hooks")
        if hook_name in hooks:
            del hooks[hook_name]
        else:
            # hook 不存在则报错，提示具体 hook_type 与实例
            raise ValueError(
                f"Hook '{hook_name}' not found in '{hook_type}' hooks of "
                f"{self.__class__.__name__} instance.",
            )

    # -------------------------
    # hook 管理：类级 hooks
    # -------------------------
    @classmethod
    def register_class_hook(
        cls,
        hook_type: AgentHookTypes,
        hook_name: str,
        hook: Callable,
    ) -> None:
        """The universal function to register a hook to the agent class, which
        will take effect for all instances of the class.

        Args:
            hook_type (`AgentHookTypes`):
                The type of the hook, indicating where the hook is to be
                triggered.
            hook_name (`str`):
                The name of the hook. If the name is already registered, the
                hook will be overwritten.
            hook (`Callable`):
                The hook function.
        """

        # hook_type 必须是 AgentBase.supported_hook_types 中的合法值
        assert (
            hook_type in cls.supported_hook_types
        ), f"Invalid hook type: {hook_type}"

        hooks = getattr(cls, f"_class_{hook_type}_hooks")
        hooks[hook_name] = hook

    @classmethod
    def remove_class_hook(
        cls,
        hook_type: AgentHookTypes,
        hook_name: str,
    ) -> None:
        """Remove a class-level hook from the agent class.

        Args:
            hook_type (`AgentHookTypes`):
                The type of the hook, indicating where the hook is to be
                triggered.
            hook_name (`str`):
                The name of the hook to remove.
        """

        assert (
            hook_type in cls.supported_hook_types
        ), f"Invalid hook type: {hook_type}"
        hooks = getattr(cls, f"_class_{hook_type}_hooks")
        if hook_name in hooks:
            del hooks[hook_name]

        else:
            raise ValueError(
                f"Hook '{hook_name}' not found in '{hook_type}' hooks of "
                f"{cls.__name__} class.",
            )

    @classmethod
    def clear_class_hooks(
        cls,
        hook_type: AgentHookTypes | None = None,
    ) -> None:
        """Clear all class-level hooks.

        Args:
            hook_type (`AgentHookTypes`, optional):
                The type of the hook to clear. If not specified, all
                class-level hooks will be cleared.
        """

        # hook_type=None 表示清空所有类型的类级 hooks
        if hook_type is None:
            for typ in cls.supported_hook_types:
                hooks = getattr(cls, f"_class_{typ}_hooks")
                hooks.clear()
        else:
            assert (
                hook_type in cls.supported_hook_types
            ), f"Invalid hook type: {hook_type}"
            hooks = getattr(cls, f"_class_{hook_type}_hooks")
            hooks.clear()

    def clear_instance_hooks(
        self,
        hook_type: AgentHookTypes | None = None,
    ) -> None:
        """If `hook_type` is not specified, clear all instance-level hooks.
        Otherwise, clear the specified type of instance-level hooks."""
        # hook_type=None 表示清空所有类型的实例级 hooks
        if hook_type is None:
            for typ in self.supported_hook_types:
                if not hasattr(self, f"_instance_{typ}_hooks"):
                    # 若子类没调用 super().__init__ 初始化 hook dict，会在这里报错
                    raise ValueError(
                        f"Call super().__init__() in the constructor "
                        f"to initialize the instance-level hooks for "
                        f"{self.__class__.__name__}.",
                    )
                hooks = getattr(self, f"_instance_{typ}_hooks")
                hooks.clear()

        else:
            assert (
                hook_type in self.supported_hook_types
            ), f"Invalid hook type: {hook_type}"
            if not hasattr(self, f"_instance_{hook_type}_hooks"):
                raise ValueError(
                    f"Call super().__init__() in the constructor "
                    f"to initialize the instance-level hooks for "
                    f"{self.__class__.__name__}.",
                )
            hooks = getattr(self, f"_instance_{hook_type}_hooks")
            hooks.clear()

    # -------------------------
    # 订阅者管理：用于多 agent 协作（MsgHub）
    # -------------------------
    def reset_subscribers(
        self,
        msghub_name: str,
        subscribers: list["AgentBase"],
    ) -> None:
        """Reset the subscribers of the agent.

        Args:
            msghub_name (`str`):
                The name of the MsgHub that manages the subscribers.
            subscribers (`list[AgentBase]`):
                A list of agents that will receive the reply message from
                this agent via their `observe` method.
        """
        # 过滤掉 self，避免自己订阅自己导致 observe 循环
        self._subscribers[msghub_name] = [_ for _ in subscribers if _ != self]

    def remove_subscribers(self, msghub_name: str) -> None:
        """Remove the msghub subscribers by the given msg hub name.

        Args:
            msghub_name (`str`):
                The name of the MsgHub that manages the subscribers.
        """
        if msghub_name not in self._subscribers:
            logger.warning(
                "MsgHub named '%s' not found",
                msghub_name,
            )
        else:
            self._subscribers.pop(msghub_name)

    @deprecated("Please use set_console_output_enabled() instead.")
    def disable_console_output(self) -> None:
        """This function will disable the console output of the agent, e.g.
        in a production environment to avoid messy logs."""
        # 旧接口：保留向下兼容
        self._disable_console_output = True

    def set_console_output_enabled(self, enabled: bool) -> None:
        """Enable or disable the console output of the agent. E.g. in a
        production environment, you may want to disable the console output to
        avoid messy logs.

        Args:
            enabled (`bool`):
                If `True`, enable the console output. If `False`, disable
                the console output.
        """
        # 注意：内部变量是 _disable_console_output，因此这里要取反
        self._disable_console_output = not enabled

    def set_msg_queue_enabled(
        self,
        enabled: bool,
        queue: Queue | None = None,
    ) -> None:
        """Enable or disable the message queue for streaming outputs.

        Args:
            enabled (`bool`):
                If `True`, enable the message queue to allow streaming
                outputs. If `False`, disable the message queue.
            queue (`Queue | None`, optional):
                The queue instance that will be used to initialize the
                message queue when `enable` is `True`.
        """
        # enabled=True：启用队列；若未提供 queue，则默认创建 asyncio.Queue(maxsize=100)
        if enabled:
            if queue is None:
                if self.msg_queue is None:
                    self.msg_queue = asyncio.Queue(maxsize=100)
            else:
                self.msg_queue = queue
        else:
            # enabled=False：清空队列引用
            self.msg_queue = None

        self._disable_msg_queue = not enabled  # 取反保存内部标志


# =============================================================================
# 关键调用链路补充说明（中文注释，不影响运行）
# =============================================================================
#
# 1) reply 的真实执行链路（含中断与广播）
# ------------------------------------
# 你通常会这样调用 agent：
#   reply_msg = await agent(*args, **kwargs)
#
# 实际执行路径：
#   AgentBase.__call__
#     -> self._reply_task = asyncio.current_task()
#     -> await self.reply(...)
#          ^ reply 方法在类创建时被 _AgentMeta 包裹：
#            pre_reply hooks -> 原 reply -> post_reply hooks
#     -> finally: await self._broadcast_to_subscribers(reply_msg)
#
# 2) interrupt 如何生效
# -------------------
# 外部调用：
#   await agent.interrupt()
#
# 执行：
#   agent._reply_task.cancel(...)  # 取消正在运行的 reply task
# 然后 __call__ 捕获 asyncio.CancelledError：
#   -> await self.handle_interrupt(...)
#   -> 仍然会广播最终 reply_msg（若返回非空）
#
# 3) 为什么 broadcast 要剥离 thinking
# ---------------------------------
# thinking 块代表 agent 的内部推理过程，框架默认不希望共享给其他 agent。
# 因此 broadcast 前会调用 _strip_thinking_blocks。
# 但注意：print() 在控制台仍可能打印 thinking（用于开发调试）。
# =============================================================================
