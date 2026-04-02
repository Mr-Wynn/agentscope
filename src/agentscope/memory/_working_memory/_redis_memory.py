# -*- coding: utf-8 -*-
"""The redis based memory storage implementation.

文件概述
========
该文件实现了基于 Redis 的工作记忆（Working Memory）存储后端 RedisMemory，
是 InMemoryMemory（纯内存存储）的**持久化、分布式替代方案**。

与 InMemoryMemory 的核心区别
============================
| 特性          | InMemoryMemory        | RedisMemory               |
|---------------|-----------------------|---------------------------|
| 存储位置      | Python 进程内存       | Redis 服务器               |
| 持久化        | 进程退出即丢失        | 可持久化，支持 TTL         |
| 多进程/分布式 | 不支持                | 天然支持                   |
| 多租户隔离    | 单实例                | user_id + session_id 隔离  |
| 性能          | O(n) 线性扫描         | Pipeline 批量操作优化       |
| 安装依赖      | 无需额外依赖          | pip install redis[async]   |

Redis 数据结构设计
==================
每条消息和标签在 Redis 中使用以下 5 种 key 类型存储：

1. **Session List**（Redis List，有序）
   key: `[prefix]user_id:{uid}:session:{sid}:messages`
   value: 按时间顺序存储的 msg_id 列表（用 rpush 追加）
   作用: 维护会话内消息的插入顺序

2. **Message Data**（Redis String，JSON 序列化）
   key: `[prefix]user_id:{uid}:session:{sid}:msg:{msg_id}`
   value: Msg.to_dict() 序列化后的 JSON 字符串
   作用: 按 msg_id 快速读取单条消息内容

3. **Mark List**（Redis List，每个 mark 一个）
   key: `[prefix]user_id:{uid}:session:{sid}:mark:{mark_name}`
   value: 属于该 mark 的 msg_id 列表
   作用: 支持 get_memory(mark=...) 按标签过滤消息

4. **Marks Index**（Redis Set）
   key: `[prefix]user_id:{uid}:session:{sid}:marks_index`
   value: 所有 mark 名称的集合
   作用: O(1) 快速获取所有 mark 列表，避免 SCAN 全量扫描
   注意: 新增功能，旧数据需通过 _scan_and_migrate_marks() 迁移

5. **_compressed_summary**（继承自 MemoryBase/StateModule，存于 Python 内存）
   不持久化到 Redis，Agent 重启后需重新设置

数据关系图
==========
    Session List             Message Data
    [msg1, msg2, msg3]  →   msg1: {name, content, ...}
                         →   msg2: {name, content, ...}
                         →   msg3: {name, content, ...}

    Mark List "round_1"     Marks Index
    [msg1, msg2]         ←  {"round_1", "round_2"}
    Mark List "round_2"
    [msg3]

多租户隔离
==========
每个 RedisMemory 实例绑定一个 (user_id, session_id) 对，
所有 key 均以此为命名空间，跨用户/跨会话操作被设计上隔离。

Pipeline 批量操作
=================
大多数写操作（add/delete/clear/update_messages_mark）使用 Redis Pipeline
将多个命令打包后一次性发送，显著减少网络往返（RTT），保证原子性。

滑动 TTL（key_ttl）
===================
若初始化时设置 key_ttl，每次读写操作后会自动刷新会话内所有 key 的过期时间，
实现"滑动窗口"式过期：只要会话持续活跃就不会过期。注意大会话慎用（SCAN 开销）。

调用链路
========
Agent（_base.py）
    └─ memory: MemoryBase（接口层）
        └─ RedisMemory（本文件，Redis 实现）
            ├─ get_memory()   ← 在每轮 LLM 调用前获取上下文消息
            ├─ add()          ← 在工具调用/消息产生后追加消息
            ├─ delete()       ← 删除特定消息（如工具调用 step 清理）
            ├─ delete_by_mark() ← 按轮次标签批量清理
            ├─ update_messages_mark() ← 标签升档/降档
            ├─ clear()        ← 会话重置
            └─ size()         ← 统计当前上下文大小

使用示例
========
    import asyncio
    from agentscope.memory._working_memory._redis_memory import RedisMemory
    from agentscope.message import Msg

    async def main():
        # 初始化（连接 Redis）
        async with RedisMemory(
            session_id="session_001",
            user_id="user_alice",
            host="localhost",
            port=6379,
            key_prefix="myapp:",        # 多 App 隔离前缀
            key_ttl=3600,               # 1 小时不活跃后自动过期
        ) as memory:

            # 添加消息
            msg1 = Msg("user", "Hello!", "user")
            msg2 = Msg("assistant", "Hi Alice!", "assistant")
            await memory.add([msg1, msg2])

            # 添加带标签的消息（用于轮次管理）
            msg3 = Msg("user", "What's 1+1?", "user")
            await memory.add(msg3, marks="round_1")

            # 获取全部消息
            all_msgs = await memory.get_memory()

            # 按标签获取
            round1_msgs = await memory.get_memory(mark="round_1")

            # 排除某标签
            non_round1 = await memory.get_memory(exclude_mark="round_1")

            # 标签迁移：round_1 → round_2
            await memory.update_messages_mark(new_mark="round_2", old_mark="round_1")

            # 按标签批量删除
            await memory.delete_by_mark("round_2")

            # 按 ID 删除
            await memory.delete([msg1.id])

            # 查看消息数量
            count = await memory.size()  # => 1 (只剩 msg2)

            # 清空当前会话
            await memory.clear()

    asyncio.run(main())

    # 外部连接池共享（生产环境推荐）
    import redis.asyncio as redis

    pool = redis.ConnectionPool(host="localhost", port=6379, db=0)
    memory = RedisMemory(
        session_id="s1",
        user_id="u1",
        connection_pool=pool,  # 多个实例共享同一连接池
    )
"""
import json
from typing import Any, TYPE_CHECKING

from ._base import MemoryBase
from ...message import Msg

if TYPE_CHECKING:
    from redis.asyncio import ConnectionPool, Redis
else:
    ConnectionPool = Any
    Redis = Any


class RedisMemory(MemoryBase):
    """Redis memory storage implementation, which supports session and user
    context.

    核心设计约束：
    - 每个实例仅操作自己的 (user_id, session_id) 命名空间；
    - 跨会话/跨用户操作不支持（设计上不允许）；
    - 所有 key 可选 key_prefix 前缀，用于多 App / 多环境隔离。

    .. note:: All the operations in this class are within a specific session
     and user context, identified by `session_id` and `user_id`. Cross-session
     or cross-user operations are not supported. For example, the
     `remove_messages` method will only remove messages that belong to the
     specified `session_id` and `user_id`.

    .. note:: All Redis keys used by this class will be prefixed by `prefix`
    (if provided) to support multi-tenant / multi-app isolation.

    **Mark Index Storage:**

    This class maintains a `marks_index` (Redis Set) to efficiently track all
    mark names within a session. When a mark is created via `add_mark()`, the
    mark name is added to this set. This allows quick retrieval of all marks
    without scanning all Redis keys. The marks_index key pattern is:
    ``user_id:{user_id}:session:{session_id}:marks_index``

    Each individual mark stores its associated message IDs in a separate Redis
    List with the key pattern:
    ``user_id:{user_id}:session:{session_id}:mark:{mark}``

    """

    SESSION_KEY = "user_id:{user_id}:session:{session_id}:messages"
    """Redis List key：按插入顺序存储该会话的所有 msg_id。
    用于 get_memory(mark=None) 时获取完整有序消息列表。
    Redis key pattern (without prefix) for storing message IDs (ordered) for
    a specific session.
    """

    SESSION_PATTERN = "user_id:{user_id}:session:{session_id}:*"
    """Redis SCAN 通配符：匹配该会话下的所有 key。
    主要用于 _refresh_session_ttl() 刷新所有 key 的过期时间。
    Redis key pattern (without prefix) for scanning all keys belong to
    a specific user and session."""

    MARK_KEY = "user_id:{user_id}:session:{session_id}:mark:{mark}"
    """Redis List key：存储带有特定 mark 的 msg_id 列表。
    每个 mark 对应一个独立的 Redis List。
    Redis key pattern (without prefix) for storing message IDs that belong
    to a specific mark.
    """

    MESSAGE_KEY = "user_id:{user_id}:session:{session_id}:msg:{msg_id}"
    """Redis String key：存储单条消息的 JSON 序列化内容。
    读取时通过 mget 批量获取，避免 N+1 查询。
    Redis key pattern (without prefix) for storing message payload data."""

    MARKS_INDEX_KEY = "user_id:{user_id}:session:{session_id}:marks_index"
    """Redis Set key：存储该会话下所有 mark 名称的集合。
    新增功能，用于快速获取所有 mark，避免每次都 SCAN 全量 key。
    旧数据（无此 key）会在首次访问时通过 _scan_and_migrate_marks() 自动迁移。
    Redis key pattern (without prefix) for storing all mark names as a set.
    This is used to avoid scanning all keys to find marks.
    """

    def __init__(
        self,
        session_id: str = "default_session",
        user_id: str = "default_user",
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        connection_pool: ConnectionPool | None = None,
        key_prefix: str = "",
        key_ttl: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Redis based storage by connecting to the Redis
        server. You can provide either the connection parameters or an
        existing connection pool.

        Args:
            session_id (`str`, default to `"default_session"`):
                The session ID for the storage.
            user_id (`str`, default to `"default_user"`):
                The user ID for the storage.
            host (`str`, default to `"localhost"`):
                The Redis server host.
            port (`int`, default to `6379`):
                The Redis server port.
            db (`int`, default to `0`):
                The Redis database index.
            password (`str | None`, optional):
                The password for the Redis server, if required.
            connection_pool (`ConnectionPool | None`, optional):
                An optional Redis connection pool. If provided, it will be used
                instead of creating a new connection.
            key_prefix (`str`, default to `""`):
                Optional Redis key prefix prepended to every key generated by
                this storage. Useful for isolating keys across
                apps/environments (e.g. `"prod"`, `"staging"`, `"myapp"`).
            key_ttl (`int | None`, default to `None`):
                The expired time in seconds for each key. If provided, the
                expiration will be refreshed on every access (sliding TTL). If
                `None`, the keys will not expire. **Note** the ttl will update
                all session related keys, so it's not recommended to set for
                large sessions.
            **kwargs (`Any`):
                Additional keyword arguments to pass to the Redis client.
        """
        try:
            import redis.asyncio as redis
        except ImportError as e:
            raise ImportError(
                "The 'redis' package is required for RedisStorage. "
                "Please install it via 'pip install redis[async]'.",
            ) from e

        super().__init__()

        self.session_id = session_id
        self.user_id = user_id
        self.key_prefix = key_prefix or ""
        self.key_ttl = key_ttl

        self._client = redis.Redis(
            host=host,
            port=port,
            db=db,
            password=password,
            connection_pool=connection_pool,
            decode_responses=True,  # 自动将 bytes 解码为 str
            **kwargs,
        )

    def get_client(self) -> Redis:
        """Get the underlying Redis client.

        Returns:
            `Redis`:
                The Redis client instance.
        """
        return self._client

    def _decode_if_bytes(self, data: Any) -> Any:
        """Helper method to decode bytes to str if needed.

        尽管初始化时设置了 decode_responses=True，某些 Redis 命令或旧版 SDK
        仍可能返回 bytes，此方法作为防御性处理。

        Args:
            data (`Any`):
                The data to decode, which may be bytes, bytearray, or str.

        Returns:
            `Any`:
                The decoded string if input was bytes/bytearray, otherwise
                the original data.
        """
        if isinstance(data, (bytes, bytearray)):
            return data.decode("utf-8")
        return data

    def _decode_list(self, data_list: list) -> list:
        """Helper method to decode a list of potential bytes.

        Args:
            data_list (`list`):
                A list that may contain bytes, bytearray, or str elements.

        Returns:
            `list`:
                A list with all bytes/bytearray elements decoded to str.
        """
        return [self._decode_if_bytes(item) for item in data_list]

    def _get_session_key(self) -> str:
        """Get the Redis key for the current session.
        生成当前会话的 Session List key，格式：
        [prefix]user_id:{user_id}:session:{session_id}:messages

        Returns:
            `str`:
                The Redis key for storing messages in the current session.
        """
        return self.key_prefix + self.SESSION_KEY.format(
            user_id=self.user_id,
            session_id=self.session_id,
        )

    def _get_session_pattern(self) -> str:
        """Get the Redis key pattern for all keys in the current session.
        生成通配符模式，用于 SCAN 命令匹配该会话所有 key，格式：
        [prefix]user_id:{user_id}:session:{session_id}:*

        Returns:
            `str`:
                The Redis key pattern for all keys in the current session.
        """
        return self.key_prefix + self.SESSION_PATTERN.format(
            user_id=self.user_id,
            session_id=self.session_id,
        )

    def _get_mark_key(self, mark: str) -> str:
        """Get the Redis key for a specific mark.
        生成某个 mark 的 List key，格式：
        [prefix]user_id:{user_id}:session:{session_id}:mark:{mark}

        Args:
            mark (`str`):
                The mark name.

        Returns:
            `str`:
                The Redis key for storing message IDs with the given mark.
        """
        return self.key_prefix + self.MARK_KEY.format(
            user_id=self.user_id,
            session_id=self.session_id,
            mark=mark,
        )

    def _get_mark_pattern(self) -> str:
        """Get the Redis key pattern for all marks in the current session.
        生成通配符模式，用于 SCAN 命令匹配该会话所有 mark key（旧数据迁移用），
        格式：[prefix]user_id:{user_id}:session:{session_id}:mark:*

        Returns:
            `str`:
                The Redis key pattern for all mark keys.
        """
        return self.key_prefix + self.MARK_KEY.format(
            user_id=self.user_id,
            session_id=self.session_id,
            mark="*",
        )

    def _get_marks_index_key(self) -> str:
        """Get the Redis key for the marks index set.
        生成 Marks Index 的 Set key，格式：
        [prefix]user_id:{user_id}:session:{session_id}:marks_index

        Returns:
            `str`:
                The Redis key for storing all mark names as a set.
        """
        return self.key_prefix + self.MARKS_INDEX_KEY.format(
            user_id=self.user_id,
            session_id=self.session_id,
        )

    def _extract_mark_from_key(self, mark_key: str) -> str:
        """Extract the mark name from a full mark key.
        从完整的 Redis mark key 中反向提取 mark 名称，用于旧数据迁移时
        通过 SCAN 扫描到的 key 还原出 mark 名。

        例：
          输入:  "myapp:user_id:u1:session:s1:mark:round_1"
          输出:  "round_1"

        Args:
            mark_key (`str`):
                The full Redis key for a mark.

        Returns:
            `str`:
                The mark name extracted from the key.
        """
        # Remove the prefix and the base pattern to get the mark name
        # Example: "prefix:user_id:xxx:session:yyy:mark:my_mark" -> "my_mark"
        prefix_pattern = self.key_prefix + self.MARK_KEY.format(
            user_id=self.user_id,
            session_id=self.session_id,
            mark="",
        )
        return mark_key.replace(prefix_pattern, "")

    def _get_message_key(self, msg_id: str) -> str:
        """Get the Redis key for a specific message.
        生成单条消息数据的 String key，格式：
        [prefix]user_id:{user_id}:session:{session_id}:msg:{msg_id}

        Args:
            msg_id (`str`):
                The message ID.

        Returns:
            `str`:
                The Redis key for storing the message data.
        """
        return self.key_prefix + self.MESSAGE_KEY.format(
            user_id=self.user_id,
            session_id=self.session_id,
            msg_id=msg_id,
        )

    async def _refresh_session_ttl(
        self,
        pipe: Any | None = None,
    ) -> None:
        """Refresh the TTL for the session keys (if `key_ttl` is set).

        实现滑动 TTL 的核心方法：
        1. 用 SCAN 遍历该会话下所有 key（分批，每批 100 个）；
        2. 对每个 key 设置 EXPIRE；
        3. 若传入了 pipe，将 EXPIRE 命令加入现有 pipeline（延迟执行）；
           否则自己创建 pipeline 立即执行。

        注意：大会话（key 数量多）时，SCAN 本身有一定开销，
        不建议为大会话开启 key_ttl。

        Args:
            pipe (`Any | None`, optional):
                An optional Redis pipeline to use. If `None`, a new pipeline
                will be created and executed immediately. If provided, the
                expired commands will be added to the pipeline without
                executing it.
        """
        if self.key_ttl is None:
            return

        # Create a new pipeline if not provided
        should_execute = pipe is None
        if pipe is None:
            pipe = self._client.pipeline()

        cursor = 0
        while True:
            cursor, keys = await self._client.scan(
                cursor,
                match=self._get_session_pattern(),
                count=100,
            )
            # Decode keys if they are bytes
            keys = self._decode_list(keys)
            for key in keys:
                await pipe.expire(key, self.key_ttl)
            if cursor == 0:
                break

        if should_execute:
            await pipe.execute()

    async def _scan_and_migrate_marks(self) -> list[str]:
        """Scan all mark keys and migrate them to the marks index.

        向后兼容迁移方法：对于不存在 marks_index 的旧会话数据，
        通过 SCAN 全量扫描所有 mark key，并将 mark 名称写入新的 marks_index Set。
        此方法只在旧数据首次被访问时调用一次，迁移后后续操作走索引路径。

        迁移步骤：
        1. SCAN 匹配 mark 通配符，收集所有 mark key；
        2. 从每个 mark key 反向提取 mark 名称；
        3. 用 Pipeline 批量 SADD 到 marks_index。

        This method is only called once for old data that doesn't have
        a marks index yet. After migration, the marks index will be
        maintained automatically.

        Returns:
            `list[str]`:
                The list of all mark keys found.
        """
        mark_keys = []
        cursor = 0
        while True:
            cursor, keys = await self._client.scan(
                cursor,
                match=self._get_mark_pattern(),
                count=50,
            )
            keys = self._decode_list(keys)
            mark_keys.extend(keys)
            if cursor == 0:
                break

        # Build the marks index
        if mark_keys:
            pipe = self._client.pipeline()
            for mark_key in mark_keys:
                mark = self._extract_mark_from_key(mark_key)
                await pipe.sadd(self._get_marks_index_key(), mark)
            await pipe.execute()

        return mark_keys

    async def _get_all_mark_keys(self) -> list[str]:
        """Get all mark keys, compatible with both old and new data.

        决策树：
        1. 尝试读 marks_index（SMEMBERS）→ 若非空，说明是新数据，直接用索引；
        2. 若 marks_index 为空 → 检查 session_key 是否存在：
           - 不存在：新会话，无数据，返回 []；
           - 存在：旧会话无索引，执行迁移 _scan_and_migrate_marks()。

        For new data (with marks index), this method uses the index directly.
        For old data (without marks index), this method scans once and
        migrates to the new structure.

        Returns:
            `list[str]`:
                The list of all mark keys.
        """
        marks_index_key = self._get_marks_index_key()

        # Try to read from the index first
        marks = await self._client.smembers(marks_index_key)
        if marks:
            # Index exists, use it
            marks = self._decode_list(list(marks))
            return [self._get_mark_key(mark) for mark in marks]

        # Index doesn't exist, check if this is a new session
        session_exists = await self._client.exists(self._get_session_key())
        if not session_exists:
            # New session, no data at all, return empty
            return []

        # Old session without index, need to scan and migrate (only once)
        mark_keys = await self._scan_and_migrate_marks()
        return mark_keys

    async def get_memory(
        self,
        mark: str | None = None,
        exclude_mark: str | None = None,
        prepend_summary: bool = True,
        **kwargs: Any,
    ) -> list[Msg]:
        """Get the messages from the memory by mark (if provided). Otherwise,
        get all messages.

        实现细节：
        1. mark=None → LRANGE session_key 获取全部 msg_id；
           mark 不为 None → LRANGE mark_key 获取带该 mark 的 msg_id；
        2. 若有 exclude_mark → LRANGE exclude_mark_key，从结果中排除；
        3. MGET 批量获取消息数据（避免 N+1 查询，一次网络往返）；
        4. 刷新 TTL（滑动过期）；
        5. 若有压缩摘要且 prepend_summary=True，在结果前插入摘要消息。

        .. note:: If `mark` and `exclude_mark` are both provided, the messages
         will be filtered by both arguments.

        .. note:: `mark` and `exclude_mark` should not overlap.

        Args:
            mark (`str | None`, optional):
                The mark to filter messages. If `None`, return all messages.
            exclude_mark (`str | None`, optional):
                The mark to exclude messages. If provided, messages with
                this mark will be excluded from the results.
            prepend_summary (`bool`, defaults to True):
                Whether to prepend the compressed summary as a message

        Returns:
            `list[Msg]`:
                The list of messages retrieved from the storage.
        """
        # Type checks
        if not (mark is None or isinstance(mark, str)):
            raise TypeError(
                f"The mark should be a string or None, but got {type(mark)}.",
            )

        if not (exclude_mark is None or isinstance(exclude_mark, str)):
            raise TypeError(
                f"The exclude_mark should be a string or None, but got "
                f"{type(exclude_mark)}.",
            )

        if mark is None:
            # Obtain the message IDs from the session list
            msg_ids = await self._client.lrange(self._get_session_key(), 0, -1)

        else:
            # Obtain the message IDs from the mark list
            msg_ids = await self._client.lrange(
                self._get_mark_key(mark),
                0,
                -1,
            )

        msg_ids = self._decode_list(msg_ids)

        # Exclude messages by exclude_mark
        if exclude_mark:
            exclude_msg_ids = await self._client.lrange(
                self._get_mark_key(exclude_mark),
                0,
                -1,
            )
            exclude_msg_ids = self._decode_list(exclude_msg_ids)
            msg_ids = [_ for _ in msg_ids if _ not in exclude_msg_ids]

        # Use mget for batch retrieval to avoid N+1 queries
        messages: list[Msg] = []
        if msg_ids:
            msg_keys = [self._get_message_key(msg_id) for msg_id in msg_ids]
            msg_data_list = await self._client.mget(msg_keys)

            for msg_data in msg_data_list:
                if msg_data is not None:
                    # Decode if bytes
                    msg_data = self._decode_if_bytes(msg_data)
                    msg_dict = json.loads(msg_data)
                    messages.append(Msg.from_dict(msg_dict))

        # Refresh TTLs
        await self._refresh_session_ttl()

        if prepend_summary and self._compressed_summary:
            return [
                Msg(
                    "user",
                    self._compressed_summary,
                    "user",
                ),
                *messages,
            ]

        return messages

    async def add(
        self,
        memories: Msg | list[Msg] | None,
        marks: str | list[str] | None = None,
        skip_duplicated: bool = True,
        **kwargs: Any,
    ) -> None:
        """Add message into the storage with the given mark (if provided).

        实现细节（原子 Pipeline 操作）：
        1. skip_duplicated=True 时，先 LRANGE session_key 获取所有已存在 ID，
           过滤出新消息（防止重复）；
        2. 用 Pipeline 原子性地执行以下操作：
           a. RPUSH session_key [msg_id, ...] ← 追加到会话列表末尾
           b. SET message_key JSON_data        ← 存储消息数据
           c. RPUSH mark_key msg_id            ← 添加到各个 mark 列表
           d. SADD marks_index_key mark_name   ← 维护 marks 索引
           e. EXPIRE [所有相关 key] key_ttl   ← 刷新 TTL（若配置）
        3. Pipeline.execute() 批量提交，减少网络往返。

        Args:
            memories (`Msg | list[Msg]`):
                The message(s) to be added.
            marks (`str | list[str] | None`, optional):
                The mark(s) to associate with the message(s). If `None`, no
                mark is associated.
            skip_duplicated (`bool`, defaults to `True`):
                If `True`, skip messages with duplicate IDs that already exist
                in the storage. If `False`, allow duplicate message IDs to be
                added to the session list (though the message data will be
                overwritten).
        """
        if memories is None:
            return

        if isinstance(memories, Msg):
            memories = [memories]

        # Normalize marks to a list
        if marks is None:
            mark_list = []
        elif isinstance(marks, str):
            mark_list = [marks]
        else:
            mark_list = marks

        # Filter out existing messages if skip_duplicated is True
        messages_to_add = memories
        if skip_duplicated:
            # Get all existing message IDs in the current session
            existing_msg_ids = await self._client.lrange(
                self._get_session_key(),
                0,
                -1,
            )
            existing_msg_ids = self._decode_list(existing_msg_ids)
            existing_msg_ids_set = set(existing_msg_ids)

            # Filter out messages that already exist
            messages_to_add = [
                m for m in memories if m.id not in existing_msg_ids_set
            ]

            # If all messages are duplicates, return early
            if not messages_to_add:
                return

        # Use pipeline for atomic operations
        pipe = self._client.pipeline()

        # Push message ids into the session list
        if messages_to_add:
            await pipe.rpush(
                self._get_session_key(),
                *[m.id for m in messages_to_add],
            )

        # Store message data and marks
        for m in messages_to_add:
            # Record the message data
            await pipe.set(
                self._get_message_key(m.id),
                json.dumps(m.to_dict(), ensure_ascii=False),
            )

            # Record the marks if provided
            for mark in mark_list:
                await pipe.rpush(self._get_mark_key(mark), m.id)
                # Maintain the marks index
                await pipe.sadd(self._get_marks_index_key(), mark)

        # Refresh TTLs
        await self._refresh_session_ttl(pipe=pipe)

        await pipe.execute()

    async def delete(
        self,
        msg_ids: list[str],
        **kwargs: Any,
    ) -> int:
        """Remove message(s) from the storage by their IDs.

        实现细节（Pipeline 批量删除）：
        对每个要删除的 msg_id，执行以下三类操作（一起打包进 Pipeline）：
        1. LREM session_key 0 msg_id      ← 从会话列表中删除（0=全部出现）
        2. DEL message_key               ← 删除消息数据
        3. LREM mark_key 0 msg_id        ← 从所有 mark 列表中删除

        返回值计算：
        Pipeline 的 results 列表包含每条命令的返回值，
        每个 msg_id 对应 2 + len(mark_keys) 条命令，
        取第 0、(2+n)、2*(2+n)... 位（即 lrem session_key 的结果）判断是否删成功。

        Args:
            msg_ids (`list[str]`):
                The list of message IDs to be removed.

        Returns:
            `int`:
                The number of messages removed.
        """
        if not msg_ids:
            return 0

        # Get all mark keys using the new method (compatible with old data)
        mark_keys = await self._get_all_mark_keys()

        pipe = self._client.pipeline()
        for msg_id in msg_ids:
            # Remove from the session (0 means remove all occurrences)
            await pipe.lrem(self._get_session_key(), 0, msg_id)

            # Remove the message data
            await pipe.delete(self._get_message_key(msg_id))

            # Remove from all marks
            for mark_key in mark_keys:
                await pipe.lrem(mark_key, 0, msg_id)

        # Refresh TTLs
        await self._refresh_session_ttl(pipe=pipe)

        results = await pipe.execute()

        # Count actual deletions from lrem results (every 3rd result
        # starting from 0)
        removed_count = sum(
            1
            for i in range(
                0,
                len(msg_ids) * (2 + len(mark_keys)),
                2 + len(mark_keys),
            )
            if results[i] > 0
        )

        return removed_count

    async def delete_by_mark(
        self,
        mark: str | list[str],
        **kwargs: Any,
    ) -> int:
        """Remove messages from the storage by their marks.

        实现细节：
        1. LRANGE mark_key 获取该 mark 下所有 msg_id；
        2. 调用 self.delete(msg_ids) 执行实际消息删除；
        3. DEL mark_key                    ← 删除 mark 列表本身
        4. SREM marks_index_key mark_name  ← 从索引中移除 mark 名
        5. 刷新 TTL。

        注意：若一个消息同时属于多个 mark，delete() 只删除消息本身及其在所有
        mark 中的引用，其他 mark 的 List 中的此 msg_id 也会被清除。

        Args:
            mark (`str | list[str]`):
                The mark(s) of the messages to be removed.

        Returns:
            `int`:
                The number of messages removed.
        """
        if isinstance(mark, str):
            mark = [mark]

        total_removed = 0

        for m in mark:
            mark_key = self._get_mark_key(m)
            msg_ids = await self._client.lrange(mark_key, 0, -1)
            msg_ids = self._decode_list(msg_ids)

            if not msg_ids:
                continue

            # Remove messages by IDs
            removed_count = await self.delete(
                msg_ids,
            )
            total_removed += removed_count

            # Delete the mark list
            await self._client.delete(mark_key)

            # Remove from the marks index
            await self._client.srem(self._get_marks_index_key(), m)

        # Refresh TTLs
        await self._refresh_session_ttl()

        return total_removed

    async def clear(self) -> None:
        """Clear all messages belong to this session from the storage.

        实现细节（完整清理，Pipeline 原子执行）：
        1. LRANGE session_key 获取所有 msg_id；
        2. 对每个 msg_id DEL message_key；
        3. DEL session_key（删除会话列表）；
        4. DEL 所有 mark_key（删除各 mark 列表）；
        5. DEL marks_index_key（删除 mark 索引）；
        6. Pipeline.execute() 原子提交。

        注意：不刷新 TTL（清空后 key 已不存在）。
        """
        msg_ids = await self._client.lrange(self._get_session_key(), 0, -1)
        msg_ids = self._decode_list(msg_ids)

        # Get all mark keys using the new method (compatible with old data)
        mark_keys = await self._get_all_mark_keys()

        pipe = self._client.pipeline()

        for msg_id in msg_ids:
            # Remove the message data
            await pipe.delete(self._get_message_key(msg_id))

        # Delete the session list
        await pipe.delete(self._get_session_key())

        # Delete all mark lists
        for mark_key in mark_keys:
            await pipe.delete(mark_key)

        # Delete the marks index
        await pipe.delete(self._get_marks_index_key())

        await pipe.execute()

    async def size(self) -> int:
        """Get the number of messages in the storage.

        使用 LLEN 获取 Session List 的长度，O(1) 操作。

        Returns:
            `int`:
                The number of messages in the storage.
        """
        size = await self._client.llen(self._get_session_key())
        await self._refresh_session_ttl()
        return size

    async def update_messages_mark(
        self,
        new_mark: str | None,
        old_mark: str | None = None,
        msg_ids: list[str] | None = None,
    ) -> int:
        """A unified method to update marks of messages in the storage (add,
        remove, or change marks).

        实现细节（Pipeline 批量操作）：

        步骤 1：确定目标 msg_id 集合
            - old_mark 不为 None → LRANGE old_mark_key → 得到候选 ID
            - old_mark 为 None   → LRANGE session_key  → 全部消息作为候选
            - 若同时提供 msg_ids → 取交集过滤

        步骤 2：判断是否需要清理 old_mark key
            若 old_mark 下所有消息都被迁移走（removing_all_from_old_mark=True），
            则删除 old_mark 的 List key 并从 marks_index 中移除。

        步骤 3：对每个目标 msg_id 执行操作（Pipeline）：
            a. LREM old_mark_key 0 msg_id   （若 old_mark 不为 None）
            b. RPUSH new_mark_key msg_id    （若 new_mark 不为 None 且不重复）
            c. SADD marks_index new_mark    （维护索引）

        三种典型用法：
            new_mark="round_2", old_mark="round_1"  → 将 round_1 的消息迁移到 round_2
            new_mark="important", msg_ids=[...]      → 为指定消息添加 important 标签
            new_mark=None, old_mark="temp"           → 删除所有消息的 temp 标签

        - If `msg_ids` is provided, the update will be applied to the messages
         with the specified IDs.
        - If `old_mark` is provided, the update will be applied to the
         messages with the specified old mark. Otherwise, the `new_mark` will
         be added to all messages (or those filtered by `msg_ids`).
        - If `new_mark` is `None`, the mark will be removed from the messages.

        Args:
            new_mark (`str | None`, optional):
                The new mark to set for the messages. If `None`, the mark
                will be removed.
            old_mark (`str | None`, optional):
                The old mark to filter messages. If `None`, this constraint
                is ignored.
            msg_ids (`list[str] | None`, optional):
                The list of message IDs to be updated. If `None`, this
                constraint is ignored.

        Returns:
            `int`:
                The number of messages updated.
        """
        # Determine which message IDs to update
        # Get source key based on old_mark
        source_key = (
            self._get_mark_key(old_mark)
            if old_mark is not None
            else self._get_session_key()
        )
        mark_msg_ids = await self._client.lrange(source_key, 0, -1)
        mark_msg_ids = self._decode_list(mark_msg_ids)

        # Check if we're removing all messages from old_mark
        removing_all_from_old_mark = old_mark is not None and (
            msg_ids is None or all(mid in set(msg_ids) for mid in mark_msg_ids)
        )

        # Filter by msg_ids if provided
        if msg_ids is not None:
            msg_ids_set = set(msg_ids)
            mark_msg_ids = [mid for mid in mark_msg_ids if mid in msg_ids_set]

        if not mark_msg_ids:
            return 0

        # Get existing IDs in new_mark list once (if needed)
        existing_ids_set = set()
        new_mark_key = None
        if new_mark is not None:
            new_mark_key = self._get_mark_key(new_mark)
            existing_ids = await self._client.lrange(new_mark_key, 0, -1)
            existing_ids = self._decode_list(existing_ids)
            existing_ids_set = set(existing_ids)

        # Use pipeline for batch operations
        pipe = self._client.pipeline()
        updated_count = 0

        for msg_id in mark_msg_ids:
            # Remove from old_mark list if applicable
            if old_mark is not None:
                await pipe.lrem(
                    self._get_mark_key(old_mark),
                    0,
                    msg_id,
                )

            # Add to new_mark list only if not already present
            if new_mark is not None and msg_id not in existing_ids_set:
                await pipe.rpush(new_mark_key, msg_id)
                existing_ids_set.add(msg_id)
                # Maintain the marks index
                await pipe.sadd(self._get_marks_index_key(), new_mark)

            # Count update only if we actually did something
            if old_mark is not None or new_mark is not None:
                updated_count += 1

        # Clean up old_mark only if we removed ALL messages from it
        if old_mark is not None and removing_all_from_old_mark:
            old_mark_key = self._get_mark_key(old_mark)
            # After lrem operations, the old mark list will be empty
            # Delete the mark key and remove from index
            await pipe.delete(old_mark_key)
            await pipe.srem(self._get_marks_index_key(), old_mark)

        await self._refresh_session_ttl(pipe=pipe)

        await pipe.execute()
        return updated_count

    async def close(self, close_connection_pool: bool | None = None) -> None:
        """Close the Redis client connection.

        使用场景：
        - 非 async with 模式时，需手动调用此方法释放连接；
        - async with 模式下，__aexit__ 会自动调用此方法。

        Args:
            close_connection_pool (`bool | None`, optional):
                Decides whether to close the connection pool used by this
                Redis client, overriding Redis.auto_close_connection_pool.
                By default, let Redis.auto_close_connection_pool decide
                whether to close the connection pool
        """
        await self._client.aclose(close_connection_pool=close_connection_pool)

    async def __aenter__(self) -> "RedisMemory":
        """Enter the async context manager.
        支持 async with 语法，进入时返回自身：
            async with RedisMemory(...) as memory:
                await memory.add(...)

        Returns:
            `RedisMemory`:
                The memory instance itself.
        """
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        """Exit the async context manager and close the session.
        退出 async with 块时自动关闭 Redis 连接，无论是否有异常。

        Args:
            exc_type (`type[BaseException] | None`):
                The exception type if an exception was raised.
            exc_value (`BaseException | None`):
                The exception instance if an exception was raised.
            traceback (`Any`):
                The traceback object if an exception was raised.
        """
        await self.close()
