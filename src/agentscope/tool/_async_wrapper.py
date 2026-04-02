# -*- coding: utf-8 -*-
"""The functions that wrap object, sync generator, and async generator
into async generators.

该模块的核心职责
================
Toolkit.call_tool_function() 对外承诺一个**统一的流式接口**：
    AsyncGenerator[ToolResponse, None]

但工具函数的返回类型五花八门：
    1. 普通 ToolResponse 对象        → _object_wrapper
    2. 同步生成器 Generator           → _sync_generator_wrapper
    3. 异步生成器 AsyncGenerator      → _async_generator_wrapper

本模块的三个包装函数负责把这三种形态统一"翻译"成 AsyncGenerator，
并在每个 chunk 输出前统一执行 postprocess_func（后处理），
保证调用方（Toolkit / Agent）只需关心一种接口。

调用链路
========
Toolkit.call_tool_function()
    ├─ 工具返回 ToolResponse        → _object_wrapper(res, postprocess_func)
    ├─ 工具返回 Generator           → _sync_generator_wrapper(res, postprocess_func)
    └─ 工具返回 AsyncGenerator      → _async_generator_wrapper(res, postprocess_func)

                      ↓ 每个 chunk 都经过
              _postprocess_tool_response(chunk, postprocess_func)
                      ↓
              最终统一 yield AsyncGenerator[ToolResponse, None]

postprocess_func 说明
=====================
每次注册工具时可以传入 postprocess_func，签名为：
    (ToolResponse) -> ToolResponse | None    # 同步
    (ToolResponse) -> Awaitable[ToolResponse | None]  # 异步

- 返回 None：保持原始 chunk 不变；
- 返回新的 ToolResponse：替换当前 chunk。

典型用途：
    - 对工具输出做脱敏处理；
    - 给结果附加额外 metadata；
    - 过滤/转换特定格式的输出。

流式工具的中断处理（_async_generator_wrapper 特有）
===================================================
当异步生成器工具在流式输出过程中收到 asyncio.CancelledError（用户中断），
包装器会捕获该异常并：
    - 若已输出过 chunk：在最后一个 chunk 的 content 中追加中断提示，
      并设置 is_interrupted=True, is_last=True；
    - 若尚未输出任何 chunk：生成一个全新的中断 ToolResponse。
这样调用方（Agent）总是能收到完整的最后一条消息，而不会因为取消而丢失通知。

TODO: handle the exception raised when yielding from async generator
 into a normal ToolResponse instance.
"""
import asyncio
from typing import AsyncGenerator, Generator, Callable, Awaitable

from ._response import ToolResponse
from ..message import TextBlock
from .._utils._common import _execute_async_or_sync_func


async def _postprocess_tool_response(
    tool_response: ToolResponse,
    postprocess_func: (
        Callable[[ToolResponse], ToolResponse | None]
        | Callable[[ToolResponse], Awaitable[ToolResponse | None]]
    )
    | None,
) -> ToolResponse:
    """对单个 ToolResponse chunk 执行后处理函数。

    三个包装函数（_object_wrapper / _sync_generator_wrapper /
    _async_generator_wrapper）在 yield 每个 chunk 之前都要经过这里，
    保证 postprocess_func 的逻辑被统一、无遗漏地执行。

    Args:
        tool_response: 原始的工具响应 chunk。
        postprocess_func: 后处理函数（同步或异步均可）。
            - 若为 None：直接返回原始 chunk；
            - 若返回 None：同样保留原始 chunk（表示"不修改"）；
            - 若返回 ToolResponse：用返回值替换原始 chunk。

    Returns:
        经过后处理的 ToolResponse（或原始对象）。

    Example::

        async def redact(resp: ToolResponse) -> ToolResponse:
            # 对结果中的敏感词做脱敏
            for block in resp.content:
                if hasattr(block, "text"):
                    block.text = block.text.replace("secret", "***")
            return resp

        processed = await _postprocess_tool_response(raw_chunk, redact)
    """
    if postprocess_func:
        processed_response = await _execute_async_or_sync_func(
            postprocess_func,
            tool_response,
        )
        if processed_response:
            return processed_response
    return tool_response


async def _object_wrapper(
    obj: ToolResponse,
    postprocess_func: (
        Callable[[ToolResponse], ToolResponse | None]
        | Callable[[ToolResponse], Awaitable[ToolResponse | None]]
    )
    | None,
) -> AsyncGenerator[ToolResponse, None]:
    """将单个 ToolResponse 对象包装为只含一个 chunk 的异步生成器。

    适用场景：工具函数直接返回 ToolResponse（非流式），此时需要将其
    包装成 AsyncGenerator 以满足 call_tool_function 的统一接口约定。

    Args:
        obj: 工具函数返回的单个 ToolResponse 对象。
        postprocess_func: 后处理函数，见 _postprocess_tool_response。

    Yields:
        经后处理后的 ToolResponse（仅 yield 一次）。

    调用方（_toolkit.py）::

        # 当工具返回普通 ToolResponse 时
        if isinstance(res, ToolResponse):
            return _object_wrapper(res, partial_postprocess_func)

        # 当工具不存在/未激活等错误场景，也用此函数快速构造单条错误响应
        return _object_wrapper(
            ToolResponse(content=[TextBlock(type="text", text="Error: ...")]),
            None,
        )

    Example::

        async def main():
            resp = ToolResponse(content=[TextBlock(type="text", text="hello")])
            async for chunk in _object_wrapper(resp, None):
                print(chunk.content[0]["text"])  # => "hello"
    """
    yield await _postprocess_tool_response(obj, postprocess_func)


async def _sync_generator_wrapper(
    sync_generator: Generator[ToolResponse, None, None],
    postprocess_func: (
        Callable[[ToolResponse], ToolResponse | None]
        | Callable[[ToolResponse], Awaitable[ToolResponse | None]]
    )
    | None,
) -> AsyncGenerator[ToolResponse, None]:
    """将同步生成器（Generator）包装为异步生成器（AsyncGenerator）。

    适用场景：工具函数使用普通 `yield` 语法做流式输出（同步生成器），
    此包装器用 `for ... in` 驱动它，并逐 chunk yield 出去，
    同时对每个 chunk 执行 postprocess_func。

    注意：同步生成器在 async 上下文中会**阻塞事件循环**（每次 `for` 迭代
    都是同步的），若工具函数计算量大，建议改用异步生成器。

    Args:
        sync_generator: 工具函数返回的同步生成器，每次 yield 一个 ToolResponse。
        postprocess_func: 后处理函数，见 _postprocess_tool_response。

    Yields:
        经后处理后的 ToolResponse chunk，顺序与同步生成器一致。

    调用方（_toolkit.py）::

        # 当工具返回同步生成器时
        if isinstance(res, Generator):
            return _sync_generator_wrapper(res, partial_postprocess_func)

    Example::

        def streaming_tool(n: int):
            # 同步流式工具示例
            for i in range(n):
                yield ToolResponse(
                    content=[TextBlock(type="text", text=str(i))],
                    stream=True,
                    is_last=(i == n - 1),
                )

        async def main():
            gen = streaming_tool(3)
            async for chunk in _sync_generator_wrapper(gen, None):
                print(chunk.content[0]["text"])   # 0, 1, 2
    """
    for chunk in sync_generator:
        yield await _postprocess_tool_response(chunk, postprocess_func)


async def _async_generator_wrapper(
    async_func: AsyncGenerator[ToolResponse, None],
    postprocess_func: (
        Callable[[ToolResponse], ToolResponse | None]
        | Callable[[ToolResponse], Awaitable[ToolResponse | None]]
    )
    | None,
) -> AsyncGenerator[ToolResponse, None]:
    """将异步生成器包装为带中断处理和后处理能力的异步生成器。

    与 _sync_generator_wrapper 的区别在于：
    1. 使用 `async for` 驱动，不阻塞事件循环，适合 I/O 密集型流式工具；
    2. **捕获 asyncio.CancelledError**，保证用户中断时调用方仍能收到
       完整的最后一条消息（含中断提示），而不是直接抛出异常导致消息丢失。

    中断处理逻辑（CancelledError 捕获后）：
        ┌─ 已输出过 chunk（last_chunk 不为 None）
        │   → 在 last_chunk.content 末尾追加中断说明 TextBlock
        │   → 设置 last_chunk.is_interrupted = True, is_last = True
        │   → yield 经后处理的 last_chunk
        └─ 尚未输出任何 chunk
            → 生成一个新的 ToolResponse，content 为中断说明
            → is_interrupted = True, is_last = True
            → yield 经后处理的新 ToolResponse

    Args:
        async_func: 工具函数返回的异步生成器，每次 yield 一个 ToolResponse。
        postprocess_func: 后处理函数，见 _postprocess_tool_response。

    Yields:
        经后处理后的 ToolResponse chunk；若被中断，最后 yield 一个中断消息。

    调用方（_toolkit.py）::

        # 当工具返回异步生成器时
        if isinstance(res, AsyncGenerator):
            return _async_generator_wrapper(res, partial_postprocess_func)

    Example::

        import asyncio
        from agentscope.tool._response import ToolResponse
        from agentscope.message import TextBlock

        async def async_streaming_tool(n: int):
            # 异步流式工具示例（模拟 LLM 逐 token 输出）
            for i in range(n):
                await asyncio.sleep(0.1)   # 模拟 I/O 等待
                yield ToolResponse(
                    content=[TextBlock(type="text", text=f"token_{i}")],
                    stream=True,
                    is_last=(i == n - 1),
                )

        async def main():
            gen = async_streaming_tool(5)
            async for chunk in _async_generator_wrapper(gen, None):
                print(chunk.content[0]["text"])

        # 中断场景：在另一个 task 中 cancel 正在运行的任务
        # 最后一个 yield 的 chunk 会追加 <system-info>中断提示</system-info>
    """

    last_chunk = None
    try:
        async for chunk in async_func:
            processed_chunk = await _postprocess_tool_response(
                chunk,
                postprocess_func,
            )
            yield processed_chunk
            last_chunk = processed_chunk

    except asyncio.CancelledError:
        # 构造中断提示 TextBlock，附加到最后一个 chunk 或单独生成
        interrupted_info = TextBlock(
            type="text",
            text="<system-info>"
            "The tool call has been interrupted by the user."
            "</system-info>",
        )
        if last_chunk:
            # 已有输出：在最后一个 chunk 上追加中断信息，复用已有内容
            last_chunk.content.append(interrupted_info)
            last_chunk.is_interrupted = True
            last_chunk.is_last = True
            yield await _postprocess_tool_response(
                last_chunk,
                postprocess_func,
            )

        else:
            # 尚无任何输出：生成一个纯中断响应
            yield await _postprocess_tool_response(
                ToolResponse(
                    content=[interrupted_info],
                    is_interrupted=True,
                    is_last=True,
                ),
                postprocess_func,
            )
