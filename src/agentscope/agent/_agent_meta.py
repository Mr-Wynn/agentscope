# -*- coding: utf-8 -*-  # 声明源文件编码为 UTF-8，避免中文注释/字符串在不同环境下出现乱码
"""The metaclass for agents in agentscope."""  # 模块文档字符串：说明本文件用于实现 Agent 的元类（保持英文 docstring 不变）

import inspect  # 用于获取函数签名（signature），并把传入参数绑定到签名上
from copy import deepcopy  # 深拷贝：避免 hook/被包裹函数之间共享同一对象造成副作用
from functools import wraps  # wraps：用于保留被装饰函数的元信息（名称、文档、签名等）
from typing import (  # typing：类型注解
    Any,  # 任意类型
    Dict,  # 字典类型
    TYPE_CHECKING,  # 仅在类型检查时为 True，用于避免运行时循环依赖
    Callable,  # 可调用对象类型
)  # typing import 结束

from .._utils._common import _execute_async_or_sync_func  # 统一执行 async/sync 的函数工具，hook 可以是同步或异步

# TYPE_CHECKING 只在静态类型检查阶段为 True（mypy/pyright）
# 运行时通常为 False；这样写可以避免运行时 import AgentBase 引发循环依赖
if TYPE_CHECKING:  # 类型检查分支
    from ._agent_base import AgentBase  # 仅用于类型检查时获得准确类型
else:  # 运行时分支
    AgentBase = "AgentBase"  # 使用字符串前向引用，避免运行时循环 import


def _normalize_to_kwargs(  # 将调用参数规范化为 kwargs dict 的工具函数
    func: Callable,  # 目标函数（例如 reply/observe/print/_reasoning/_acting）
    self: Any,  # 目标函数绑定的实例（通常是 agent）
    *args: Any,  # 调用者传入的位置参数
    **kwargs: Any,  # 调用者传入的关键字参数
) -> dict:  # 返回一个 dict，表示规范化后的关键字参数
    """Normalize the provided positional and keyword arguments into a
    keyword arguments dictionary that matches the function signature."""  # 保持英文 docstring 不变

    # 这个函数的目标：
    # - 把 (*args, **kwargs) 按照 func 的签名（signature）绑定成一个“完整的参数字典”
    # - 自动补齐默认值（apply_defaults）
    # - 最终返回一个不包含 self 的 dict，供 hook 链路统一处理

    sig = inspect.signature(func)  # 解析 func 的函数签名
    try:  # 尝试执行参数绑定
        # Bind the provided arguments to the function signature
        bound = sig.bind(self, *args, **kwargs)  # 将 self/args/kwargs 绑定到签名；若不匹配会抛 TypeError
        # Apply the default values for parameters
        bound.apply_defaults()  # 为未提供但有默认值的参数填入默认值

        # Return the arguments in a dictionary format
        res = dict(bound.arguments)  # bound.arguments 是 mapping（含 self），这里转成 dict
        res.pop("self")  # 移除 self：hook 不需要也不应该去改 self
        return res  # 返回规范化后的参数字典

    except TypeError as e:  # 参数绑定失败（参数缺失、名称错误、位置参数过多等）
        # If failed to bind, we raise a TypeError with more context
        param_names = list(sig.parameters.keys())  # 期望的参数名列表（含 self）
        provided_args = len(args)  # 实际提供的位置参数个数（不含 self）
        provided_kwargs = list(kwargs.keys())  # 实际提供的关键字参数名

        # 抛出更可读的异常，附带“期望/实际参数”信息，便于开发者定位调用问题
        raise TypeError(
            f"Failed to bind parameters for function '{func.__name__}': {e}\n"
            f"Expected parameters: {param_names}\n"
            f"Provided {provided_args} positional args and kwargs: "
            f"{provided_kwargs}",
        ) from e  # 保留原始异常上下文


def _wrap_with_hooks(  # 将原始函数包装为“带前后 hook 的异步 wrapper”
    original_func: Callable,  # 需要被包装的原始函数（通常是 async 方法）
) -> Callable:  # 返回包装后的可调用对象
    """A decorator to wrap the original async function with pre- and post-hooks

    Args:
        original_func (`Callable`):
            The original async function to be wrapped with hooks.
    """  # 保持英文 docstring 不变

    # func_name 用于拼接 hook 容器的属性名。
    # 这里把函数名中的下划线全部去掉：
    # - reply -> reply
    # - observe -> observe
    # - print -> print
    # - _reasoning -> reasoning
    # - _acting -> acting
    # 这样可以避免 hook 容器出现双下划线命名（例如 _instance_pre__reasoning_hooks）
    func_name = original_func.__name__.replace("_", "")  # 去掉下划线得到规范化名称

    @wraps(original_func)  # 保留 original_func 的元信息（名称/文档/签名等）
    async def async_wrapper(  # 实际执行的包装函数：统一处理 pre/post hooks + 调用原函数
        self: AgentBase,  # agent 实例
        *args: Any,  # 调用者传入的位置参数
        **kwargs: Any,  # 调用者传入的关键字参数
    ) -> Any:  # 返回值类型与 original_func 一致（reply 返回 Msg；observe/print 返回 None 等）
        """The wrapped function, which call the pre- and post-hooks before and
        after the original function."""  # 保持英文 docstring 不变

        # Unify all positional and keyword arguments into a keyword arguments
        normalized_kwargs = _normalize_to_kwargs(  # 将调用参数统一成 kwargs dict
            original_func,  # 使用 original_func 的签名
            self,  # self 参与 bind
            *args,  # 原始位置参数
            **kwargs,  # 原始关键字参数
        )

        current_normalized_kwargs = normalized_kwargs  # 当前生效的参数 dict，可能被 pre-hook 改写

        # 确保实例与类上都存在对应 hook 容器（这些通常在 AgentBase.__init__ 与类属性中初始化）
        # 对于 func_name == reply：需要
        # - self._instance_pre_reply_hooks / self._instance_post_reply_hooks
        # - self.__class__._class_pre_reply_hooks / self.__class__._class_post_reply_hooks
        assert (
            hasattr(self, f"_instance_pre_{func_name}_hooks")
            and hasattr(self, f"_instance_post_{func_name}_hooks")
            and hasattr(self.__class__, f"_class_pre_{func_name}_hooks")
            and hasattr(self.__class__, f"_class_post_{func_name}_hooks")
        ), f"Hooks for {func_name} not found in {self.__class__.__name__}"  # 若缺失，提示是哪个函数的 hooks 没找到

        # pre-hooks
        # 执行顺序：实例级 pre-hook 先执行，再执行类级 pre-hook（按 OrderedDict 插入顺序）
        pre_hooks = list(
            getattr(self, f"_instance_pre_{func_name}_hooks").values(),  # instance pre hooks
        ) + list(
            getattr(self, f"_class_pre_{func_name}_hooks").values(),  # class pre hooks
        )
        for pre_hook in pre_hooks:  # 依次执行每个 pre-hook
            modified_keywords = await _execute_async_or_sync_func(  # hook 既可能是 sync 也可能是 async
                pre_hook,  # hook 函数
                self,  # 第一个参数传 self
                deepcopy(current_normalized_kwargs),  # 传入参数 dict 的深拷贝，避免 hook 修改共享对象
            )
            if modified_keywords is not None:  # hook 返回 None 表示不修改参数
                assert isinstance(modified_keywords, dict), (  # 返回值必须是 dict
                    f"Pre-hook must return a dict of keyword arguments, rather"
                    f" than {type(modified_keywords)} from hook "
                    f"{pre_hook.__name__}"
                )
                current_normalized_kwargs = modified_keywords  # 使用 hook 返回的新参数 dict 覆盖旧值

        # original function
        # handle positional and keyword arguments specifically
        # 这里对参数 dict 做了一个“约定式拆分”：
        # - 如果 dict 里包含 key == "args"，则把它当作要传给 original_func 的位置参数序列
        # - 如果 dict 里包含 key == "kwargs"，则把它当作要传给 original_func 的关键字参数 dict
        # - 其余 key-value 作为普通关键字参数传给 original_func
        # 这样 pre-hook 可以通过改写 "args"/"kwargs" 来动态改变原函数调用方式
        args = current_normalized_kwargs.get("args", [])  # 从参数 dict 提取 args（默认空 list）
        kwargs = current_normalized_kwargs.get("kwargs", {})  # 从参数 dict 提取 kwargs（默认空 dict）
        others = {  # 其余参数（排除 args/kwargs 这两个保留键）
            k: v
            for k, v in current_normalized_kwargs.items()
            if k not in ["args", "kwargs"]
        }
        current_output = await original_func(  # 调用原始函数
            self,  # 传 self
            *args,  # 展开位置参数（可能由 hook 改写）
            **others,  # 展开普通关键字参数
            **kwargs,  # 展开 kwargs（可能由 hook 改写）
        )

        # post_hooks
        # 执行顺序：实例级 post-hook 先执行，再执行类级 post-hook
        post_hooks = list(
            getattr(self, f"_instance_post_{func_name}_hooks").values(),  # instance post hooks
        ) + list(
            getattr(self, f"_class_post_{func_name}_hooks").values(),  # class post hooks
        )
        for post_hook in post_hooks:  # 依次执行每个 post-hook
            modified_output = await _execute_async_or_sync_func(  # 同样支持 sync/async hook
                post_hook,  # hook 函数
                self,  # self
                deepcopy(current_normalized_kwargs),  # 参数 dict 深拷贝，防止 hook 互相影响
                deepcopy(current_output),  # 输出也深拷贝，避免 hook 对输出对象的原地修改造成副作用
            )
            if modified_output is not None:  # 返回 None 表示不修改输出
                current_output = modified_output  # 用 hook 返回的新输出替换旧输出
        return current_output  # 返回最终输出（可能被 post-hook 改写）

    return async_wrapper  # 返回包装后的函数（会替换到类方法上）


class _AgentMeta(type):  # Agent 的元类：在类创建阶段自动包裹 reply/observe/print
    """The agent metaclass that wraps the agent's reply, observe and print
    functions with pre- and post-hooks."""  # 保持英文 docstring 不变

    def __new__(mcs, name: Any, bases: Any, attrs: Dict) -> Any:  # 创建类对象时调用
        """Wrap the agent's functions with hooks."""  # 保持英文 docstring 不变

        # __new__ 的核心作用：
        # - 当某个 Agent 子类定义/覆盖了 reply/print/observe 方法时
        # - 在类真正生成前，把这些方法替换成“带 hook 的 wrapper”
        # - 从而实现：调用 agent.reply(...) 时自动触发 pre/post hooks
        for func_name in [  # 需要 hook 包裹的公共方法
            "reply",
            "print",
            "observe",
        ]:
            if func_name in attrs:  # 仅当子类在 attrs 里定义了该方法（即本类覆盖/实现了它）
                attrs[func_name] = _wrap_with_hooks(attrs[func_name])  # 替换为 wrapper

        return super().__new__(mcs, name, bases, attrs)  # 调用 type.__new__ 创建最终类对象


class _ReActAgentMeta(_AgentMeta):  # ReAct Agent 的元类：在 _AgentMeta 的基础上增加对内部方法的 hook
    """The ReAct metaclass that adds pre- and post-hooks for the _reasoning
    and _acting functions."""  # 保持英文 docstring 不变

    def __new__(mcs, name: Any, bases: Any, attrs: Dict) -> Any:  # 创建 ReAct Agent 类对象时调用
        """Wrap the ReAct agent's _reasoning and _acting functions with
        hooks."""  # 保持英文 docstring 不变

        # 对 ReAct 特有的内部步骤方法也进行 hook 包裹：
        # - _reasoning：推理阶段
        # - _acting：行动/工具调用阶段
        # 注意：_wrap_with_hooks 内部会把方法名中的下划线去掉，因此 hook 容器名会是 reasoning/acting
        for func_name in [
            "_reasoning",
            "_acting",
        ]:
            if func_name in attrs:  # 仅当子类定义了该方法才包裹
                attrs[func_name] = _wrap_with_hooks(attrs[func_name])  # 替换为 wrapper

        return super().__new__(mcs, name, bases, attrs)  # 交给父元类继续处理 reply/print/observe


# =============================================================================
# 复杂逻辑示例 + 调用链路（写在注释里，便于以后读源码时直接理解）
# =============================================================================
#
# 【A】元类做了什么？
# -----------------
# 假设你定义一个 Agent：
#
#   class MyAgent(AgentBase):
#       async def reply(self, msg: str) -> Msg:
#           ...
#
# Python 在创建 MyAgent 类对象时，会调用 _AgentMeta.__new__，此时 attrs 中包含 reply。
# _AgentMeta 会把 attrs["reply"] 替换为 _wrap_with_hooks(reply) 返回的 async_wrapper。
#
# 最终调用链变成：
#   await my_agent.reply(msg)
#     -> async_wrapper(self, msg)
#        -> _normalize_to_kwargs(reply, self, msg)
#        -> 执行 pre_reply hooks（实例级 -> 类级）
#        -> 执行原始 reply
#        -> 执行 post_reply hooks（实例级 -> 类级）
#        -> 返回最终 Msg
#
# 这也是为什么在 AgentBase 里注册 hooks（register_instance_hook / register_class_hook）后，
# 不需要你手动在 reply 里调用 hooks：元类已经自动完成“方法级别的织入（AOP）”。
#
# 【B】参数为什么要 normalize？
# ---------------------------
# reply 可能被多种方式调用：
#   await agent.reply("hi")
#   await agent.reply(msg="hi")
#   await agent.reply("hi", temperature=0)
#
# 如果 hooks 直接处理 args/kwargs，会非常麻烦。
# _normalize_to_kwargs 使用 inspect.signature(...).bind(...) 把参数绑定为统一 dict，
# 并通过 apply_defaults 补齐默认值。
# 这样 hook 永远只处理一个 dict，逻辑更简单，也更少 bug。
#
# 【C】pre-hook 如何修改参数？（实际例子）
# -------------------------------------
# 例子：把 msg 做 strip，并注入 trace_id
#
#   def pre_hook(self, kwargs):
#       if "msg" in kwargs and isinstance(kwargs["msg"], str):
#           kwargs["msg"] = kwargs["msg"].strip()
#       kwargs["trace_id"] = "t-123"
#       return kwargs
#
# 注册（伪代码）：
#   agent.register_instance_hook("pre_reply", "strip_and_trace", pre_hook)
#
# 执行时：async_wrapper 会收到 hook 返回的新 dict，并将其作为后续 hook 和原 reply 的输入。
#
# 【D】为什么要特殊处理 "args" / "kwargs"？
# --------------------------------------
# 某些方法可能写成：
#   async def reply(self, *args, **kwargs):
#       ...
#
# 此时 _normalize_to_kwargs 绑定后，可能得到类似：
#   {"args": ("hi",), "kwargs": {"temperature": 0}}
#
# pre-hook 可以直接改写：
#   kwargs_dict["args"] = ["hi!!!"]
#   kwargs_dict["kwargs"]["temperature"] = 0.2
#
# wrapper 会把它们解包为：
#   await original_func(self, *args, **others, **kwargs)
# 从而实现“hook 控制调用方式”。
#
# 【E】post-hook 如何修改输出？（实际例子）
# --------------------------------------
# reply 常返回 Msg，对输出做统一加工很常见：
#   def post_hook(self, kwargs, out_msg):
#       out_msg.metadata = out_msg.metadata or {}
#       out_msg.metadata["trace_id"] = kwargs.get("trace_id")
#       return out_msg
#
# 这样就能在不侵入 reply 业务逻辑的情况下，给所有输出加 metadata。
#
# 【F】为什么 hook 输入输出要 deepcopy？
# -----------------------------------
# - 避免多个 hooks 之间共享同一对象导致“互相污染”
# - 避免 hook 无意间修改参数/输出对象，影响后续逻辑或外部引用
# 代价是性能会差一点，但换来更强的可预期性（尤其对复杂对象和多 hook 链路）。
