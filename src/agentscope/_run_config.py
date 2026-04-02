# -*- coding: utf-8 -*-
"""The run instance configuration in agentscope."""

from contextvars import ContextVar  # ContextVar：协程/线程安全的“上下文变量”，用于保存每个 run 的配置


class _ConfigCls:  # 运行实例配置的包装类（供 agentscope 内部使用）
    """The run instance configuration in agentscope."""

    def __init__(
        self,
        run_id: ContextVar[str],  # 当前 run 的唯一标识（通常由上层初始化）
        project: ContextVar[str],  # 项目名（用于 Studio 展示、日志等）
        name: ContextVar[str],  # run 名称（通常用于区分多次实验/运行）
        created_at: ContextVar[str],  # run 创建时间（字符串形式，便于序列化/展示）
        trace_enabled: ContextVar[bool],  # 是否开启 tracing（链路追踪）
    ) -> None:
        """The constructor for _Config class."""
        # 这里并不创建 ContextVar，而是“接收外部传入的 ContextVar”，并保存引用。
        # 这样可以在不同模块中共享同一组 ContextVar，并通过 set/get 在当前上下文中读写。
        self._run_id = run_id  # 保存 run_id ContextVar
        self._created_at = created_at  # 保存 created_at ContextVar
        self._project = project  # 保存 project ContextVar
        self._name = name  # 保存 name ContextVar
        self._trace_enabled = trace_enabled  # 保存 trace_enabled ContextVar

    # -------------------------
    # run_id 属性：对外以普通属性形式暴露，内部通过 ContextVar.get/set 读写
    # -------------------------
    @property
    def run_id(self) -> str:
        """Get the run ID."""
        return self._run_id.get()  # 从当前上下文读取 run_id

    @run_id.setter
    def run_id(self, value: str) -> None:
        """Set the run ID."""
        self._run_id.set(value)  # 写入当前上下文的 run_id

    # -------------------------
    # created_at 属性
    # -------------------------
    @property
    def created_at(self) -> str:
        """Get the creation time."""
        return self._created_at.get()  # 从当前上下文读取创建时间

    @created_at.setter
    def created_at(self, value: str) -> None:
        """Set the creation time."""
        self._created_at.set(value)  # 写入当前上下文的创建时间

    # -------------------------
    # project 属性
    # -------------------------
    @property
    def project(self) -> str:
        """Get the project name."""
        return self._project.get()  # 从当前上下文读取项目名

    @project.setter
    def project(self, value: str) -> None:
        """Set the project name."""
        self._project.set(value)  # 写入当前上下文的项目名

    # -------------------------
    # name 属性
    # -------------------------
    @property
    def name(self) -> str:
        """Get the run name."""
        return self._name.get()  # 从当前上下文读取 run 名称

    @name.setter
    def name(self, value: str) -> None:
        """Set the run name."""
        self._name.set(value)  # 写入当前上下文的 run 名称

    # -------------------------
    # trace_enabled 属性
    # -------------------------
    @property
    def trace_enabled(self) -> bool:
        """Get whether tracing is enabled."""
        return self._trace_enabled.get()  # 从当前上下文读取 tracing 是否开启

    @trace_enabled.setter
    def trace_enabled(self, value: bool) -> None:
        """Set whether tracing is enabled."""
        self._trace_enabled.set(value)  # 写入当前上下文的 tracing 开关


# 说明（关键背景，写成中文注释便于理解）：
# - ContextVar 的核心价值：在异步并发场景下，不同协程可以拥有各自独立的上下文变量值，互不干扰。
# - 在 Agentscope 中，一个“run”可能对应一次实验/一次会话/一次执行实例。
#   run_id/project/name/created_at/trace_enabled 这类信息经常需要被各个模块读取。
# - 通过 _ConfigCls 把 ContextVar 包装成属性，调用方可以用更自然的方式：
#     _config.run_id / _config.project / _config.trace_enabled
#   而不需要显式写：
#     _run_id_ctx.get() / _run_id_ctx.set(...)
# - 注意：这个文件只定义“包装类”，真正 ContextVar 的初始化（默认值设置）通常在包的其他位置完成。
