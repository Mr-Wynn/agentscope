# -*- coding: utf-8 -*-
"""The dashscope API model classes."""
import copy  # 用于深拷贝 content_blocks（例如在流式解析时保存 last_content）
import collections  # 用于 defaultdict 累积 tool_calls（按 index 聚合）
import json  # 解析环境变量 headers（DASHSCOPE_API_HEADERS）
import os  # 读取环境变量
import warnings  # tool_choice 兼容（required/any -> auto）时发出 DeprecationWarning
from datetime import datetime  # 统计耗时、生成默认时间戳
from http import HTTPStatus  # 处理 dashscope 返回的 HTTP 状态码
from typing import (
    Any,
    AsyncGenerator,
    Generator,
    Union,
    TYPE_CHECKING,
    List,
    Literal,
    Type,
)
from pydantic import BaseModel  # structured_model：以 Pydantic 约束结构化输出
from aioitertools import iter as giter  # 把 dashscope response generator 统一为 async iterable

from ._model_base import ChatModelBase  # 模型基类：约定统一的 __call__ 返回 ChatResponse
from ._model_response import ChatResponse  # agentscope 内部统一的 chat 响应对象
from ._model_usage import ChatUsage  # 统一的 token usage 统计结构
from .._utils._common import (
    _json_loads_with_repair,  # 解析 tool arguments，带自动修复（容错不完整 JSON）
    _parse_streaming_json_dict,  # 流式 tool arguments 解析：每 chunk 修复成 dict
    _create_tool_from_base_model,  # structured_model -> 工具 schema（强制模型按 schema 输出）
)
from ..message import TextBlock, ToolUseBlock, ThinkingBlock  # 统一的 message content block
from ..tracing import trace_llm  # tracing 装饰器：记录 LLM 调用耗时/输入输出等
from ..types import JSONSerializableObject  # JSON 可序列化对象类型
from .._logging import logger  # 项目 logger

# TYPE_CHECKING 分支只给静态类型检查用，避免运行时依赖 dashscope SDK 导致循环/重依赖
if TYPE_CHECKING:
    from dashscope.api_entities.dashscope_response import GenerationResponse
    from dashscope.api_entities.dashscope_response import (
        MultiModalConversationResponse,
    )
else:
    GenerationResponse = (
        "dashscope.api_entities.dashscope_response.GenerationResponse"
    )
    MultiModalConversationResponse = (
        "dashscope.api_entities.dashscope_response."
        "MultiModalConversationResponse"
    )


class DashScopeChatModel(ChatModelBase):
    """The DashScope chat model class, which unifies the Generation and
    MultimodalConversation APIs into one method.

    This class provides a unified interface for DashScope API by automatically
    selecting between text-only (Generation API) and multimodal
    (MultiModalConversation API) endpoints. The `multimodality` parameter
    allows explicit control over API selection:

    - When `multimodality=True`: Forces use of MultiModalConversation API
      for handling images, videos, and other multimodal inputs
    - When `multimodality=False`: Forces use of Generation API for
      text-only processing
    - When `multimodality=None` (default): Automatically selects the API
      based on model name (e.g., models with "-vl" suffix or starting
      with "qvq" will use MultiModalConversation API)

    This design enables seamless switching between text and multimodal
    models without changing code structure, making it easier to work with
    DashScope's diverse model offerings.
    """

    def __init__(
        self,
        model_name: str,
        api_key: str,
        stream: bool = True,
        enable_thinking: bool | None = None,
        multimodality: bool | None = None,
        generate_kwargs: dict[str, JSONSerializableObject] | None = None,
        base_http_api_url: str | None = None,
        stream_tool_parsing: bool = True,
        **_kwargs: Any,
    ) -> None:
        """Initialize the DashScope chat model.

        Args:
            model_name (`str`):
                The model names.
            api_key (`str`):
                The dashscope API key.
            stream (`bool`):
                The streaming output or not
            enable_thinking (`bool | None`, optional):
                Enable thinking or not, only support Qwen3, QwQ, DeepSeek-R1.
                Refer to `DashScope documentation
                <https://help.aliyun.com/zh/model-studio/deep-thinking>`_
                for more details.
            multimodality (`bool | None`, optional):
                Whether to use multimodal conversation API. If `True`,
                it will use `dashscope.AioMultiModalConversation.call`
                to process multimodal inputs such as images and text. If
                `False`, it will use
                `dashscope.aigc.generation.AioGeneration.call` to process
                text inputs. If `None` (default), the choice is based on
                the model name.
            generate_kwargs (`dict[str, JSONSerializableObject] | None`, \
            optional):
               The extra keyword arguments used in DashScope API generation,
               e.g. `temperature`, `seed`.
            base_http_api_url (`str | None`, optional):
                The base URL for DashScope API requests. If not provided,
                the default base URL from the DashScope SDK will be used.
            stream_tool_parsing (`bool`, default to `True`):
                Whether to parse incomplete tool use JSON in streaming mode
                with auto-repair. If True, partial JSON (e.g., `'{"a": "x'`)
                is repaired to valid dicts (`{"a": "x"}`) in real-time for
                immediate tool function input. Otherwise, the input field
                remains {} until the final chunk arrives.
            **_kwargs (`Any`):
                Additional keyword arguments.
        """
        # DashScope SDK/接口限制：启用 enable_thinking 时必须 stream=True
        if enable_thinking and not stream:
            logger.info(
                "In DashScope API, `stream` must be True when "
                "`enable_thinking` is True. ",
            )
            stream = True

        super().__init__(model_name, stream)  # 初始化 ChatModelBase（保存 model_name/stream）

        # 保存配置：api_key、是否启用 thinking、多模态策略、默认 generation 参数等
        self.api_key = api_key
        self.enable_thinking = enable_thinking
        self.multimodality = multimodality
        self.generate_kwargs = generate_kwargs or {}
        self.stream_tool_parsing = stream_tool_parsing

        # 可选：覆盖 DashScope SDK 的 base_http_api_url（用于私有部署/代理等）
        if base_http_api_url is not None:
            import dashscope

            dashscope.base_http_api_url = base_http_api_url
        # 允许通过环境变量注入额外 headers（例如企业网关、灰度标记等）
        # 约定：DASHSCOPE_API_HEADERS 是一个 JSON object 字符串
        headers = os.getenv("DASHSCOPE_API_HEADERS")
        if headers:
            try:
                headers = json.loads(str(headers))
                if not isinstance(headers, dict):
                    # 这里复用 JSONDecodeError 让 except 统一处理
                    raise json.JSONDecodeError("", "", 0)

                # 如果 generate_kwargs 里也传了 headers，环境变量作为默认，显式传入覆盖/追加
                if self.generate_kwargs.get("headers"):
                    headers.update(self.generate_kwargs["headers"])

                self.generate_kwargs["headers"] = headers

            except json.JSONDecodeError:
                logger.warning(
                    "Failed to parse DASHSCOPE_API_HEADERS environment "
                    "variable as JSON. It should be a JSON object.",
                )

    @trace_llm  # tracing：记录一次 LLM 调用（输入消息、耗时、tokens 等）
    async def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        tool_choice: Literal["auto", "none", "required"] | str | None = None,
        structured_model: Type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Get the response from the dashscope
        Generation/MultimodalConversation API by the given arguments.

        .. note:: We unify the dashscope generation and multimodal conversation
         APIs into one method, since they support similar arguments and share
         the same functionality.

        Args:
            messages (`list[dict[str, Any]]`):
                A list of dictionaries, where `role` and `content` fields are
                required.
            tools (`list[dict] | None`, default `None`):
                The tools JSON schemas that the model can use.
            tool_choice (`Literal["auto", "none", "required"] | str \
             |  None`,  default `None`):
                Controls which (if any) tool is called by the model.
                 Can be "auto", "none", "required", or specific tool name.
                 Note: DashScope API only supports "auto" and "none", so
                 "required" will be converted to "auto".
                 For more details, please refer to
                 https://help.aliyun.com/zh/model-studio/qwen-function-calling
            structured_model (`Type[BaseModel] | None`, default `None`):
                A Pydantic BaseModel class that defines the expected structure
                for the model's output. When provided, the model will be forced
                to return data that conforms to this schema by automatically
                converting the BaseModel to a tool function and setting
                `tool_choice` to enforce its usage. This enables structured
                output generation.

                .. note:: When `structured_model` is specified,
                    both `tools` and `tool_choice` parameters are ignored,
                    and the model will only perform structured output
                    generation without calling any other tools.

            **kwargs (`Any`):
                The keyword arguments for DashScope chat completions API,
                e.g. `temperature`, `max_tokens`, `top_p`, etc. Please
                refer to `DashScope documentation
                <https://help.aliyun.com/zh/dashscope/developer-reference/api-details>`_
                for more detailed arguments.
        """
        import dashscope  # 运行时导入，避免无 dashscope 依赖时 import 失败

        # 汇总请求参数：messages、model、stream 等 + 默认 generate_kwargs + 额外 kwargs
        kwargs = {
            "messages": messages,
            "model": self.model_name,
            "stream": self.stream,
            "result_format": "message",  # 统一为 message 格式，便于解析 message/tool_calls
            # agentscope 约定：stream=True 时 incremental_output 也必须为 True
            "incremental_output": self.stream,
            **self.generate_kwargs,
            **kwargs,
        }

        # tools：需要按 DashScope API 的 function schema 格式传入
        if tools:
            kwargs["tools"] = self._format_tools_json_schemas(tools)

        # tool_choice：DashScope 只支持 auto/none 或指定 function
        if tool_choice:
            # 兼容历史传参：required/any 统一转 auto，并通过 warning 提醒
            if tool_choice in ["any", "required"]:
                warnings.warn(
                    f"'{tool_choice}' is not supported by DashScope API. "
                    "It will be converted to 'auto'.",
                    DeprecationWarning,
                )
                tool_choice = "auto"

            self._validate_tool_choice(tool_choice, tools)  # 基类/父类提供的校验
            kwargs["tool_choice"] = self._format_tool_choice(tool_choice)

        # enable_thinking：若实例级设置了且本次调用没显式传入，则注入到 kwargs
        if (
            self.enable_thinking is not None
            and "enable_thinking" not in kwargs
        ):
            kwargs["enable_thinking"] = self.enable_thinking

        # structured_model：把“结构化输出”转成“强制调用某个 tool”来实现
        # 设计：
        # - _create_tool_from_base_model(structured_model) -> 生成一个 function tool schema
        # - tools 只保留这个 tool
        # - tool_choice 强制指定该 tool name
        if structured_model:
            if tools or tool_choice:
                logger.warning(
                    "structured_model is provided. Both 'tools' and "
                    "'tool_choice' parameters will be overridden and "
                    "ignored. The model will only perform structured output "
                    "generation without calling any other tools.",
                )
            format_tool = _create_tool_from_base_model(structured_model)
            kwargs["tools"] = self._format_tools_json_schemas(
                [format_tool],
            )
            kwargs["tool_choice"] = self._format_tool_choice(
                format_tool["function"]["name"],
            )

        start_datetime = datetime.now()  # 记录开始时间用于统计耗时

        # 选择 DashScope API：
        # - multimodality=True 强制走多模态
        # - multimodality=False 强制走文本 generation
        # - multimodality=None 则基于模型名推断：qvq* 或包含 -vl 走多模态
        if self.multimodality or (
            self.multimodality is None
            and (
                self.model_name.startswith(
                    "qvq",
                )
                or "-vl" in self.model_name
            )
        ):
            response = await dashscope.AioMultiModalConversation.call(
                api_key=self.api_key,
                **kwargs,
            )

        else:
            response = await dashscope.aigc.generation.AioGeneration.call(
                api_key=self.api_key,
                **kwargs,
            )

        # stream=True：返回一个 async generator，每个 chunk 解析成 ChatResponse 逐步 yield
        if self.stream:
            return self._parse_dashscope_stream_response(
                start_datetime,
                response,
                structured_model,
            )

        # stream=False：一次性解析完整响应
        parsed_response = await self._parse_dashscope_generation_response(
            start_datetime,
            response,
            structured_model,
        )

        return parsed_response

    # pylint: disable=too-many-branches, too-many-statements
    async def _parse_dashscope_stream_response(
        self,
        start_datetime: datetime,
        response: Union[
            AsyncGenerator[GenerationResponse, None],
            AsyncGenerator[MultiModalConversationResponse, None],
            Generator[MultiModalConversationResponse, None, None],
        ],
        structured_model: Type[BaseModel] | None = None,
    ) -> AsyncGenerator[ChatResponse, Any]:
        """Given a DashScope streaming response generator, extract the content
            blocks and usages from it and yield ChatResponse objects.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (
                `Union[AsyncGenerator[GenerationResponse, None], \
                AsyncGenerator[MultiModalConversationResponse, None], \
                Generator[MultiModalConversationResponse, None, None]]`
            ):
                DashScope streaming response (async) generator
                (GenerationResponse or MultiModalConversationResponse).
            structured_model (`Type[BaseModel] | None`, default `None`):
                A Pydantic BaseModel class that defines the expected structure
                for the model's output.

        Returns:
            AsyncGenerator[ChatResponse, Any]:
                An async generator that yields ChatResponse objects containing
                the content blocks and usage information for each chunk in the
                streaming response.

        .. note::
            If `structured_model` is not `None`, the expected structured output
            will be stored in the metadata of the `ChatResponse`.
        """
        # 累积变量：DashScope 流式返回的是“增量片段”，这里累积成完整文本/推理/工具调用参数
        acc_content, acc_thinking_content = "", ""
        acc_tool_calls = collections.defaultdict(dict)  # index -> {id,name,arguments}
        last_input_objs = {}  # tool_id -> 上次修复后的 dict（用于增量修复 JSON）
        metadata = None  # structured_model 模式下，把结构化结果挂到 ChatResponse.metadata
        last_content = None  # 保存最后一次 yield 的 content_blocks（用于流式末尾补全 tool input）
        usage = None  # tokens 用量
        response_id: str | None = None  # request_id（用于 trace/调试）

        # giter：把 response（可能是 sync generator / async generator）统一为 async for 可迭代
        async for chunk in giter(response):
            if chunk.status_code != HTTPStatus.OK:
                raise RuntimeError(
                    f"Failed to get response from _ API: {chunk}",
                )

            if response_id is None:
                response_id = getattr(chunk, "request_id", None)

            message = chunk.output.choices[0].message

            # Update reasoning content：DashScope 会把 reasoning_content 单独字段增量返回
            if isinstance(message.get("reasoning_content"), str):
                acc_thinking_content += message["reasoning_content"]

            # Update text content：content 可能是 str 或 list（多模态时 list 里含 {text: ...}）
            if isinstance(message.content, str):
                acc_content += message.content
            elif isinstance(message.content, list):
                for item in message.content:
                    if isinstance(item, dict) and "text" in item:
                        acc_content += item["text"]

            # Update tool calls：工具调用在流式中也可能是分片拼接的
            for tool_call in message.get("tool_calls", []):
                index = tool_call.get("index", 0)  # tool_calls 数组下标（DashScope 在流式分片里会带 index）

                # id/name/arguments 都可能分片出现，需要拼接
                if "id" in tool_call and tool_call["id"] != acc_tool_calls[
                    index
                ].get("id"):
                    acc_tool_calls[index]["id"] = (
                        acc_tool_calls[index].get("id", "") + tool_call["id"]
                    )

                if "function" in tool_call:
                    func = tool_call["function"]
                    if "name" in func:
                        acc_tool_calls[index]["name"] = (
                            acc_tool_calls[index].get("name", "")
                            + func["name"]
                        )

                    if "arguments" in func:
                        acc_tool_calls[index]["arguments"] = (
                            acc_tool_calls[index].get("arguments", "")
                            + func["arguments"]
                        )

            # Build content blocks：每个 chunk 都构建一份“累积后的” blocks 返回给上层
            content_blocks: list[TextBlock | ToolUseBlock | ThinkingBlock] = []

            # thinking block：只要累积不为空就放进去（方便 UI 实时展示推理）
            if acc_thinking_content:
                content_blocks.append(
                    ThinkingBlock(
                        type="thinking",
                        thinking=acc_thinking_content,
                    ),
                )

            # text block：只要累积不为空就放进去
            if acc_content:
                content_blocks.append(
                    TextBlock(
                        type="text",
                        text=acc_content,
                    ),
                )

            # tool_use blocks：对每个累积的 tool_call 构建 ToolUseBlock
            for tool_call in acc_tool_calls.values():
                # 只有 stream_tool_parsing=True 才在中间 chunk 里尝试解析 tool input
                tool_id = tool_call.get("id", "")
                input_str = tool_call.get("arguments")

                if self.stream_tool_parsing:
                    # 关键：流式 JSON 修复
                    # - input_str 可能是 '{"a": "x' 这种不完整 JSON
                    # - _parse_streaming_json_dict 会尽量修复为 dict，并参考 last_input_objs[tool_id]
                    repaired_input = _parse_streaming_json_dict(
                        input_str,
                        last_input_objs.get(tool_id),
                    )
                    last_input_objs[tool_id] = repaired_input

                else:
                    # 不解析：中途统一返回空 dict，等流式结束后再一次性解析最终 arguments
                    repaired_input = {}

                content_blocks.append(
                    ToolUseBlock(
                        type="tool_use",
                        id=tool_id,
                        name=tool_call.get("name", ""),
                        input=repaired_input,
                        raw_input=input_str,  # 保存原始字符串，便于末尾补全解析
                    ),
                )

                # structured_model 模式：把“工具输入 dict”当作结构化输出放进 metadata
                if structured_model:
                    metadata = repaired_input

            # usage：DashScope 有时会在某些 chunk 上带 usage
            if chunk.usage:
                usage = ChatUsage(
                    input_tokens=chunk.usage.input_tokens,
                    output_tokens=chunk.usage.output_tokens,
                    time=(datetime.now() - start_datetime).total_seconds(),
                    metadata=chunk.usage,
                )

            if content_blocks:
                _kwargs: dict[str, Any] = {
                    "content": content_blocks,
                    "usage": usage,
                    "metadata": metadata,
                }
                if response_id:
                    _kwargs["id"] = response_id
                parsed_chunk = ChatResponse(**_kwargs)
                yield parsed_chunk
                last_content = copy.deepcopy(content_blocks)  # 保存最后一次输出，用于流式结束后的补全

        # 如果关闭了 stream_tool_parsing：中途 tool input 都是 {}，这里在流式结束后补全最后一次输出
        if not self.stream_tool_parsing and last_content and acc_tool_calls:
            metadata = None
            # 在 last_content 里原地更新 tool_use block 的 input
            for block in last_content:
                if block.get("type") == "tool_use":
                    block["input"] = input_obj = _json_loads_with_repair(
                        str(block.get("raw_input") or "{}"),
                    )

                    if structured_model:
                        metadata = input_obj

            _final_kwargs: dict[str, Any] = {
                "content": last_content,
                "usage": usage,
                "metadata": metadata,
            }
            if response_id:
                _final_kwargs["id"] = response_id
            yield ChatResponse(**_final_kwargs)

    async def _parse_dashscope_generation_response(
        self,
        start_datetime: datetime,
        response: Union[
            GenerationResponse,
            MultiModalConversationResponse,
        ],
        structured_model: Type[BaseModel] | None = None,
    ) -> ChatResponse:
        """Given a DashScope GenerationResponse object, extract the content
        blocks and usages from it.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (
                `Union[GenerationResponse, MultiModalConversationResponse]`
            ):
                Dashscope GenerationResponse | MultiModalConversationResponse
                object to parse.
            structured_model (`Type[BaseModel] | None`, default `None`):
                A Pydantic BaseModel class that defines the expected structure
                for the model's output.

        Returns:
            ChatResponse (`ChatResponse`):
                A ChatResponse object containing the content blocks and usage.

        .. note::
            If `structured_model` is not `None`, the expected structured output
            will be stored in the metadata of the `ChatResponse`.
        """
        # Collect the content blocks from the response.
        if response.status_code != 200:
            raise RuntimeError(response)

        content_blocks: List[TextBlock | ToolUseBlock] = []
        metadata: dict | None = None

        message = response.output.choices[0].message
        content = message.get("content")

        # 解析普通文本输出（content 可能是 str，也可能是 list[{text:...}]）
        if response.output.choices[0].message.get("content") not in [
            None,
            "",
            [],
        ]:
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and "text" in item:
                        content_blocks.append(
                            TextBlock(
                                type="text",
                                text=item["text"],
                            ),
                        )
            else:
                content_blocks.append(
                    TextBlock(
                        type="text",
                        text=content,
                    ),
                )

        # tool_calls：把 function call 转成 ToolUseBlock（name + parsed input + id）
        if message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                input_ = _json_loads_with_repair(
                    tool_call["function"].get(
                        "arguments",
                        "{}",
                    )
                    or "{}",
                )
                content_blocks.append(
                    ToolUseBlock(
                        type="tool_use",
                        name=tool_call["function"]["name"],
                        input=input_,
                        id=tool_call["id"],
                    ),
                )

                if structured_model:
                    metadata = input_

        # Usage information
        usage = None
        if response.usage:
            usage = ChatUsage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                time=(datetime.now() - start_datetime).total_seconds(),
                metadata=response.usage,
            )

        resp_kwargs: dict[str, Any] = {
            "content": content_blocks,
            "usage": usage,
            "metadata": metadata,
        }
        response_id = getattr(response, "request_id", None)
        if response_id:
            resp_kwargs["id"] = response_id

        return ChatResponse(**resp_kwargs)

    def _format_tools_json_schemas(
        self,
        schemas: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Format the tools JSON schema into required format for DashScope API.

        Args:
            schemas (`dict[str, dict[str, Any]]`):
                The tools JSON schemas.
        """
        # DashScope 期望的 tools schema：每个元素必须是：{"type":"function","function":{...}}
        for value in schemas:
            if (
                not isinstance(value, dict)
                or "type" not in value
                or value["type"] != "function"
                or "function" not in value
            ):
                raise ValueError(
                    f"Each schema must be a dict with 'type' as 'function' "
                    f"and 'function' key, got {value}",
                )

        return schemas

    def _format_tool_choice(
        self,
        tool_choice: Literal["auto", "none", "required"] | str | None,
    ) -> str | dict | None:
        """Format tool_choice parameter for API compatibility.

        Args:
            tool_choice (`Literal["auto", "none", "required"] | str \
            | None`, default  `None`):
                Controls which (if any) tool is called by the model. For more
                details, please refer to
                https://help.aliyun.com/zh/model-studio/qwen-function-calling

        Returns:
            `dict | None`:
                The formatted tool choice configuration dict, or None if
                    tool_choice is None.
        """
        # DashScope 的 tool_choice 支持：
        # - None：不传
        # - "auto" / "none"
        # - 指定 tool 名称：需要格式化为 {"type":"function","function":{"name":...}}
        if tool_choice is None:
            return None
        if tool_choice in ["auto", "none"]:
            return tool_choice
        if tool_choice == "required":
            return "auto"
        return {"type": "function", "function": {"name": tool_choice}}
