# -*- coding: utf-8 -*-
"""The state module in agentscope.

该模块提供了 StateModule 基类，用于支持 AgentScope 中对象（如 Agent、Memory 等）
的状态序列化（state_dict）和反序列化（load_state_dict）功能，类似于 PyTorch 中
nn.Module 的参数管理机制。

核心设计思路：
- 任何继承自 StateModule 的类，可以通过 register_state() 方法注册需要持久化的属性；
- 通过嵌套 StateModule 子模块，自动递归地保存/恢复整个对象树的状态；
- 支持自定义序列化/反序列化函数，以处理非 JSON 原生类型（如自定义对象、numpy 数组等）。

使用示例（Usage Example）：

    # --- 基础使用 ---
    class MyAgent(StateModule):
        def __init__(self, name: str, score: float):
            super().__init__()
            self.name = name
            self.score = score
            # 将 name 和 score 注册为需要持久化的状态
            self.register_state("name")
            self.register_state("score")

    agent = MyAgent("Alice", 98.5)

    # 导出状态字典
    state = agent.state_dict()
    # state => {"name": "Alice", "score": 98.5}

    # 从状态字典恢复
    new_agent = MyAgent("", 0.0)
    new_agent.load_state_dict(state)
    # new_agent.name => "Alice", new_agent.score => 98.5

    # --- 嵌套子模块 ---
    class MemoryModule(StateModule):
        def __init__(self, capacity: int):
            super().__init__()
            self.capacity = capacity
            self.register_state("capacity")

    class ComplexAgent(StateModule):
        def __init__(self):
            super().__init__()
            self.memory = MemoryModule(100)   # 子模块自动被追踪
            self.level = 1
            self.register_state("level")

    ca = ComplexAgent()
    state = ca.state_dict()
    # state => {"memory": {"capacity": 100}, "level": 1}

    # --- 自定义序列化函数（处理非 JSON 原生类型） ---
    import datetime

    class TimestampAgent(StateModule):
        def __init__(self):
            super().__init__()
            self.created_at = datetime.datetime.now()
            self.register_state(
                "created_at",
                custom_to_json=lambda dt: dt.isoformat(),
                custom_from_json=datetime.datetime.fromisoformat,
            )

    ta = TimestampAgent()
    state = ta.state_dict()
    # state => {"created_at": "2024-01-01T12:00:00"}

    new_ta = TimestampAgent()
    new_ta.load_state_dict(state)
    # new_ta.created_at => datetime.datetime(2024, 1, 1, 12, 0, 0)
"""

import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Any, Optional

from ..types import JSONSerializableObject


@dataclass
class _JSONSerializeFunction:
    """存储属性的自定义序列化/反序列化函数对。

    Attributes:
        to_json: 将属性原始值转换为 JSON 可序列化对象的函数。
                 若为 None，则要求属性本身是 JSON 原生可序列化类型。
        load_json: 将 JSON 数据还原为属性原始类型的函数。
                   若为 None，则直接将 JSON 值赋给属性。
    """

    to_json: Optional[Callable[[Any], Any]] = None
    """The function converting the original data to JSON data."""
    load_json: Optional[Callable[[Any], Any]] = None
    """The function converting the JSON data to original data."""


class StateModule:
    """AgentScope 中支持嵌套状态序列化与反序列化的基类。

    StateModule 提供类似 PyTorch nn.Module 的状态管理能力：
    - 子模块（isinstance(value, StateModule)）在赋值时自动被注册到 _module_dict；
    - 普通属性需通过 register_state() 显式注册到 _attribute_dict 才会被持久化；
    - state_dict() 递归导出所有已注册属性和子模块的状态；
    - load_state_dict() 递归恢复状态。
    """

    def __init__(self) -> None:
        """初始化 StateModule，创建子模块字典和属性字典。

        _module_dict: 保存所有 StateModule 类型的子属性，key 为属性名。
        _attribute_dict: 保存所有通过 register_state() 注册的普通属性，
                         以及对应的序列化函数。
        """
        # 有序字典，保存所有 StateModule 类型的子模块，key 为属性名
        self._module_dict = OrderedDict()
        # 有序字典，保存所有通过 register_state() 注册的普通属性及其序列化函数
        self._attribute_dict = OrderedDict()

    def __setattr__(self, key: str, value: Any) -> None:
        """拦截属性赋值，自动将 StateModule 类型的子对象注册到 _module_dict。

        当赋值的 value 是 StateModule 实例时，将其记录到 _module_dict 中，
        以便 state_dict() 和 load_state_dict() 能递归处理子模块。

        Args:
            key: 属性名。
            value: 属性值。若为 StateModule 实例，则自动加入 _module_dict。

        Raises:
            AttributeError: 若在调用 super().__init__() 之前就尝试赋值
                            StateModule 类型的属性（此时 _module_dict 尚未初始化）。
        """
        if isinstance(value, StateModule):
            if not hasattr(self, "_module_dict"):
                raise AttributeError(
                    f"Call the super().__init__() method within the "
                    f"constructor of {self.__class__.__name__} before setting "
                    f"any attributes.",
                )
            # 将子模块记录到 _module_dict，key 为属性名
            self._module_dict[key] = value
        super().__setattr__(key, value)

    def __delattr__(self, key: str) -> None:
        """拦截属性删除，同步从 _module_dict 和 _attribute_dict 中移除记录。

        Args:
            key: 要删除的属性名。
        """
        # 若该属性是子模块，从 _module_dict 中移除
        if key in self._module_dict:
            self._module_dict.pop(key)
        # 若该属性是已注册的状态属性，从 _attribute_dict 中移除
        if key in self._attribute_dict:
            self._attribute_dict.pop(key)
        super().__delattr__(key)

    def state_dict(self) -> dict:
        """递归导出当前模块及所有子模块的状态字典。

        遍历 _module_dict 中的子模块，递归调用其 state_dict()；
        遍历 _attribute_dict 中的普通属性，使用注册时提供的 to_json 函数
        （若有）进行序列化，否则直接返回属性值。

        Returns:
            `dict`:
                键为属性名，值为对应状态的字典。嵌套子模块的状态以嵌套
                字典的形式存储。

        Example::

            class Inner(StateModule):
                def __init__(self):
                    super().__init__()
                    self.x = 1
                    self.register_state("x")

            class Outer(StateModule):
                def __init__(self):
                    super().__init__()
                    self.inner = Inner()
                    self.y = 2
                    self.register_state("y")

            outer = Outer()
            print(outer.state_dict())
            # => {"inner": {"x": 1}, "y": 2}
        """
        state = {}
        # 递归处理子模块（StateModule 类型的属性）
        for key in self._module_dict:
            attr = getattr(self, key, None)
            if isinstance(attr, StateModule):
                state[key] = attr.state_dict()

        # 处理通过 register_state() 注册的普通属性
        for key in self._attribute_dict:
            attr = getattr(self, key)
            to_json_function = self._attribute_dict[key].to_json
            if to_json_function is not None:
                # 使用自定义序列化函数转换
                state[key] = to_json_function(attr)
            else:
                # 直接使用原始值（需为 JSON 原生可序列化类型）
                state[key] = attr

        return state

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> None:
        """从状态字典中递归恢复当前模块及所有子模块的状态。

        遍历 _module_dict 中的子模块，递归调用其 load_state_dict()；
        遍历 _attribute_dict 中的普通属性，使用注册时提供的 load_json 函数
        （若有）进行反序列化，否则直接赋值。

        Args:
            state_dict (`dict`):
                要加载的状态字典，通常由 state_dict() 方法生成。
            strict (`bool`, defaults to `True`):
                若为 True，当模块中已注册的 key 在 state_dict 中不存在时，
                抛出 KeyError；若为 False，则跳过缺失的 key。

        Raises:
            KeyError: 当 strict=True 且 state_dict 中缺少已注册的 key 时抛出。

        Example::

            agent = MyAgent("Alice", 98.5)
            state = agent.state_dict()

            new_agent = MyAgent("", 0.0)
            new_agent.load_state_dict(state)
            # new_agent.name => "Alice"
        """
        # 递归恢复子模块的状态
        for key in self._module_dict:
            if key not in state_dict:
                if strict:
                    raise KeyError(
                        f"Key '{key}' not found in state_dict. Ensure that "
                        f"the state_dict contains all required keys.",
                    )
                continue
            self._module_dict[key].load_state_dict(state_dict[key])

        # 恢复通过 register_state() 注册的普通属性
        for key in self._attribute_dict:
            if key not in state_dict:
                if strict:
                    raise KeyError(
                        f"Key '{key}' not found in state_dict. Ensure that "
                        f"the state_dict contains all required keys.",
                    )
                continue
            from_json_func = self._attribute_dict[key].load_json
            if from_json_func is not None:
                # 使用自定义反序列化函数还原属性值
                setattr(self, key, from_json_func(state_dict[key]))
            else:
                # 直接赋值（JSON 原生类型）
                setattr(self, key, state_dict[key])

    def register_state(
        self,
        attr_name: str,
        custom_to_json: Callable[[Any], JSONSerializableObject] | None = None,
        custom_from_json: Callable[[JSONSerializableObject], Any]
        | None = None,
    ) -> None:
        """将一个属性注册为需要持久化的状态变量。

        注册后，该属性将在 state_dict() 时被导出，并在 load_state_dict() 时被恢复。

        注意：
        - 属性必须在调用 register_state() 之前已经赋值（即属性已存在）；
        - 若未提供 custom_to_json，则属性值必须是 JSON 原生可序列化类型
          （如 int、float、str、list、dict 等）；
        - 同一属性不能既是子模块（StateModule 类型）又被 register_state() 注册。

        Args:
            attr_name (`str`):
                要注册为状态变量的属性名。
            custom_to_json (`Callable[[Any], JSONSerializableObject] | None`, optional):
                自定义序列化函数，将属性值转换为 JSON 可序列化的格式。
                若为 None，则要求属性值本身是 JSON 原生可序列化类型。
            custom_from_json (`Callable[[JSONSerializableObject], Any] | None`, optional):
                自定义反序列化函数，将 JSON 数据还原为属性的原始类型。
                若为 None，则直接将 JSON 值赋给属性。

        Raises:
            TypeError: 若未提供 custom_to_json 且属性不是 JSON 可序列化类型。
            ValueError: 若该属性已作为子模块（StateModule）注册。

        Example::

            import datetime

            class MyModule(StateModule):
                def __init__(self):
                    super().__init__()
                    self.count = 0
                    self.created_at = datetime.datetime.now()

                    # 注册 JSON 原生类型属性
                    self.register_state("count")

                    # 注册需要自定义序列化的属性
                    self.register_state(
                        "created_at",
                        custom_to_json=lambda dt: dt.isoformat(),
                        custom_from_json=datetime.datetime.fromisoformat,
                    )
        """
        # 获取属性当前值，用于验证
        attr = getattr(self, attr_name)

        if custom_to_json is None:
            # 未提供自定义序列化函数时，验证属性是否为 JSON 原生可序列化类型
            try:
                json.dumps(attr)
            except Exception as e:
                raise TypeError(
                    f"Attribute '{attr_name}' is not JSON serializable. "
                    "Please provide a custom function to convert the "
                    "attribute to a JSON-serializable format.",
                ) from e

        # 同一属性不能既是子模块又被 register_state() 注册
        if attr_name in self._module_dict:
            raise ValueError(
                f"Attribute `{attr_name}` is already registered as a module. ",
            )

        # 将属性及其序列化函数对注册到 _attribute_dict
        self._attribute_dict[attr_name] = _JSONSerializeFunction(
            to_json=custom_to_json,
            load_json=custom_from_json,
        )
