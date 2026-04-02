# -*- coding: utf-8 -*-
"""The SQLAlchemy database storage module, which supports storing messages in
a SQL database using SQLAlchemy ORM (e.g., SQLite, PostgreSQL, MySQL).

文件概述
========
该文件实现了基于 SQLAlchemy ORM 的工作记忆持久化后端 AsyncSQLAlchemyMemory，
是 InMemoryMemory / RedisMemory 的 **SQL 关系型数据库替代方案**。

与其他 Memory 实现的对比
========================
| 特性          | InMemoryMemory    | RedisMemory          | AsyncSQLAlchemyMemory    |
|---------------|-------------------|----------------------|--------------------------|
| 存储后端      | Python 进程内存   | Redis                | SQLite/PostgreSQL/MySQL  |
| 持久化        | 进程退出即丢失    | 可持久化（TTL 控制） | 完整持久化               |
| 查询能力      | Python 线性过滤   | 基于 key 模式        | SQL 完整查询能力          |
| 事务支持      | 无                | Pipeline 原子操作    | ACID 事务                |
| 多租户隔离    | 单实例            | key 命名空间         | user_id + session_id     |
| 适用场景      | 开发测试/轻量级   | 分布式高性能          | 生产持久化/需 SQL 查询    |

数据库表结构设计（4 张表）
===========================

1. **users 表**（UserTable）
   ┌──────────────┬──────────┐
   │ id (PK)      │ VARCHAR  │  ← user_id（如 "alice"）
   └──────────────┴──────────┘

2. **session 表**（SessionTable）
   ┌──────────────┬──────────┐
   │ id (PK)      │ VARCHAR  │  ← session_id（如 "chat_001"）
   │ user_id (FK) │ VARCHAR  │  ← 外键 → users.id
   └──────────────┴──────────┘

3. **message 表**（MessageTable）——核心消息存储
   ┌──────────────────────────┬──────────┐
   │ id (PK)                  │ VARCHAR  │  ← 复合 ID = "{user_id}-{session_id}-{msg_id}"
   │ msg                      │ JSON     │  ← Msg.to_dict() 序列化的完整消息内容
   │ session_id (FK)          │ VARCHAR  │  ← 外键 → session.id
   │ index (索引列)            │ BIGINT   │  ← 插入顺序序号，用于 ORDER BY 保序
   └──────────────────────────┴──────────┘

4. **message_mark 表**（MessageMarkTable）——标签关联表（多对多中间表）
   ┌───────────────────┬──────────┐
   │ msg_id (PK, FK)   │ VARCHAR  │  ← 外键 → message.id，CASCADE DELETE
   │ mark (PK)         │ VARCHAR  │  ← 标签名称（如 "round_1"）
   └───────────────────┴──────────┘

关系图：
    UserTable 1──* SessionTable 1──* MessageTable *──* MessageMarkTable

复合主键设计（msg.id → 数据库 id）
====================================
Msg 对象的 id 是全局唯一的（shortuuid），但为了支持多用户/多会话，
数据库中使用复合 ID 作为 message.id 的主键：
    数据库 id = "{user_id}-{session_id}-{msg_id}"

好处：即使不同用户的 msg_id 碰巧相同，也不会冲突。
查询时通过 `session_id` 过滤隔离不同会话的数据。

index 列的作用
==============
SQL 数据库不保证行的物理存储顺序。为了保证 get_memory() 返回消息的正确
插入顺序，MessageTable 使用 index（BIGINT）列记录每条消息的序号，
所有查询都通过 ORDER BY index 排序。

_get_next_index() 通过 MAX(index) + 1 获取下一个序号，保证连续递增。

延迟初始化（Lazy Init）
========================
`_create_table()` 使用 `_initialized` 标志实现延迟初始化：
- 只在第一次实际操作时创建表和 user/session 记录；
- 避免在 __init__ 中进行异步 I/O（Python 不支持 async __init__）；
- 会话失效重建时自动重置 _initialized=False，触发重新初始化。

Session 管理（两种模式）
=========================
1. **AsyncEngine 模式**（默认，内部管理 Session）：
   传入 engine，内部维护 `_session_factory`，按需自动创建/重建 AsyncSession。
   
2. **AsyncSession 模式**（外部托管）：
   传入已有 session，`_session_factory=None`，直接使用外部 session。
   适合连接池场景（多个 Memory 实例共享同一 session）。

session property 负责检查当前 session 的有效性，失效时自动重建（仅内部模式）。

显式删除 marks（跨数据库兼容性）
=================================
delete() 方法在删除 MessageTable 行之前，会先**显式删除** MessageMarkTable
中相关的 mark 记录，而不是依赖 `CASCADE DELETE`。

原因：
- SQLAlchemy bulk delete 绕过 ORM 级联（不触发 ORM 事件）；
- SQLite 默认不开启外键约束（`PRAGMA foreign_keys = ON` 需手动启用）；
- 显式删除在所有数据库引擎和配置下都可靠工作。

调用链路
========
Agent（_base.py）
    └─ memory: MemoryBase（接口层）
        └─ AsyncSQLAlchemyMemory（本文件，SQL 实现）
            ├─ get_memory()              ← 每轮 LLM 调用前读取上下文
            ├─ add()                     ← 工具调用/消息产生后追加
            ├─ delete() / delete_by_mark() ← 消息清理
            ├─ update_messages_mark()    ← 标签管理（内部路由到 3 个私有方法）
            │     ├─ _replace_message_mark()  ← UPDATE 替换标签
            │     ├─ _add_message_mark()      ← INSERT 添加标签
            │     └─ _remove_message_mark()   ← DELETE 移除标签
            ├─ size()                    ← 统计消息数量
            └─ clear()                  ← 清空会话

使用示例
========
    import asyncio
    from sqlalchemy.ext.asyncio import create_async_engine
    from agentscope.memory._working_memory._sqlalchemy_memory import (
        AsyncSQLAlchemyMemory,
    )
    from agentscope.message import Msg

    async def main():
        # ── SQLite（开发/测试）──────────────────────────────────────────
        engine = create_async_engine("sqlite+aiosqlite:///chat.db", echo=False)

        async with AsyncSQLAlchemyMemory(
            engine_or_session=engine,
            session_id="session_001",
            user_id="alice",
        ) as memory:

            # 添加消息
            msg1 = Msg("user", "Hello!", "user")
            msg2 = Msg("assistant", "Hi Alice!", "assistant")
            await memory.add([msg1, msg2])

            # 添加带标签的消息
            msg3 = Msg("user", "What is 1+1?", "user")
            await memory.add(msg3, marks="round_1")

            # 获取全部消息（按 index 顺序）
            all_msgs = await memory.get_memory()             # [msg1, msg2, msg3]

            # 按标签过滤
            round1 = await memory.get_memory(mark="round_1")  # [msg3]

            # 排除标签
            others = await memory.get_memory(exclude_mark="round_1")  # [msg1, msg2]

            # 标签迁移：round_1 → round_2（UPDATE message_mark）
            await memory.update_messages_mark(new_mark="round_2", old_mark="round_1")

            # 添加额外标签（不移除原有标签）
            await memory.update_messages_mark(new_mark="important", msg_ids=[msg1.id])

            # 按标签批量删除
            await memory.delete_by_mark("round_2")

            # 按 ID 删除
            await memory.delete([msg1.id])

            # 消息数量
            count = await memory.size()  # => 1（只剩 msg2）

            # 清空当前会话
            await memory.clear()

        # ── PostgreSQL（生产环境）──────────────────────────────────────
        pg_engine = create_async_engine(
            "postgresql+asyncpg://user:pwd@localhost/mydb",
        )
        memory = AsyncSQLAlchemyMemory(
            engine_or_session=pg_engine,
            session_id="s1",
            user_id="bob",
        )
        await memory.add(Msg("user", "test", "user"))
        await memory.close()

    asyncio.run(main())
"""
from typing import Any

from sqlalchemy import (
    Column,
    String,
    JSON,
    BigInteger,
    ForeignKey,
    select,
    delete,
    update,
    func,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
)
from sqlalchemy.orm import declarative_base, relationship

from ._base import MemoryBase
from ...message import Msg

# SQLAlchemy ORM 的声明基类，所有 ORM 表模型都继承自它
Base: Any = declarative_base()


class AsyncSQLAlchemyMemory(MemoryBase):
    """The SQLAlchemy memory storage class for storing messages in a SQL
    database using SQLAlchemy ORM, such as SQLite, PostgreSQL, MySQL, etc.

    核心特点：
    - 完整 ACID 事务支持；
    - 支持任意 SQLAlchemy 兼容数据库（SQLite/PostgreSQL/MySQL 等）；
    - 延迟初始化（首次操作时建表），避免 async __init__ 问题；
    - 支持 async with 上下文管理器自动关闭 session。

    .. note:: All the operations in this class are within a specific session
     and user context, identified by `session_id` and `user_id`. Cross-session
     or cross-user operations are not supported. For example, the
     `remove_messages` method will only remove messages that belong to the
     specified `session_id` and `user_id`.

    """

    class MessageTable(Base):
        """The default message table definition.
        核心消息存储表，每行对应一条 Msg，以 JSON 格式存储完整消息体。
        使用 index 列保证消息的插入顺序（ORDER BY index）。
        """

        __tablename__ = "message"
        """The table name"""

        id = Column(String(255), primary_key=True)
        """The id column, we use the f"{user_id}-{session_id}-{message_id}"
        as the primary key to ensure uniqueness across users and sessions.
        
        设计原因：
        - Msg.id 本身是全局唯一的 shortuuid，但为了跨用户/跨会话隔离，
          拼入 user_id 和 session_id 作为复合 ID，避免不同用户的 msg_id
          碰巧相同时产生冲突。
        """

        msg = Column(JSON, nullable=False)
        """The message JSON content column
        存储 Msg.to_dict() 序列化后的完整消息内容（dict），
        读取时通过 Msg.from_dict() 反序列化。
        """

        session = relationship(
            "SessionTable",
            back_populates="messages",
        )
        """The foreign key to the session id relationship"""

        session_id = Column(
            String(255),
            ForeignKey("session.id"),
            nullable=False,
        )
        """The foreign key to the session id"""

        index = Column(BigInteger, nullable=False, index=True)
        """The index column for ordering messages, so that we can retrieve
        messages in the order they were added.
        
        SQL 不保证行的物理存储顺序，此列用于记录消息的插入序号（0, 1, 2...），
        get_memory() 通过 ORDER BY index 保证返回消息的正确顺序。
        """

    class MessageMarkTable(Base):
        """The default message mark table definition.
        消息-标签多对多关联表（中间表）。
        每行表示"某条消息拥有某个标签"，联合主键 (msg_id, mark) 保证唯一。
        设置了 CASCADE DELETE，消息删除时关联标签记录也会被删除
        （但代码中仍会显式删除以确保跨数据库兼容性）。
        """

        __tablename__ = "message_mark"
        """The table name"""

        msg_id = Column(
            String(255),
            ForeignKey("message.id", ondelete="CASCADE"),
            primary_key=True,
        )
        """The message id column
        外键指向 message.id，CASCADE DELETE 保证 message 行删除时此行也被删除。
        """

        mark = Column(String(255), primary_key=True)
        """The mark column
        标签名称（如 "round_1", "important"），与 msg_id 联合构成主键，
        保证同一消息同一标签不会重复插入。
        """

    class SessionTable(Base):
        """The default session table definition.
        会话表，记录每个会话归属的用户，并通过关系维护会话内的所有消息。
        """

        __tablename__ = "session"
        """The table name"""

        id = Column(String(255), primary_key=True)
        """The session id column"""

        user = relationship("UserTable", back_populates="sessions")
        """The foreign key to the user id relationship"""

        user_id = Column(String(255), ForeignKey("users.id"), nullable=False)
        """The foreign key to the user id"""

        messages = relationship("MessageTable", back_populates="session")
        """The relationship to messages"""

    class UserTable(Base):
        """The default user table definition.
        用户表，记录所有注册过的用户，是多租户隔离的顶层容器。
        """

        __tablename__ = "users"
        """The table name"""

        id = Column(String(255), primary_key=True)
        """The user id column"""

        sessions = relationship("SessionTable", back_populates="user")
        """The relationship to sessions"""

    def __init__(
        self,
        engine_or_session: AsyncEngine | AsyncSession,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> None:
        """Initialize the SqlAlchemyDBStorage with a SQLAlchemy session.

        Args:
            engine_or_session (`AsyncEngine | AsyncSession`):
                The SQLAlchemy asynchronous engine or session to use for
                database operations. If you're using a connection pool, maybe
                you want to pass in an `AsyncSession` instance.
            session_id (`str | None`, optional):
                The session ID for the messages. If `None`, a default session
                ID will be used.
            user_id (`str | None`, optional):
                The user ID for the messages. If `None`, a default user ID
                will be used.

        Raises:
            `ValueError`:
                If the `engine` parameter is not an instance of
                `sqlalchemy.ext.asyncio.AsyncEngine` or `sqlalchemy.
                ext.asyncio.AsyncSession`.
        """
        super().__init__()

        self._db_session: AsyncSession | None = None

        if isinstance(engine_or_session, AsyncEngine):
            # Engine 模式：内部维护 session_factory，按需创建/重建 session
            self._session_factory = async_sessionmaker(
                bind=engine_or_session,
                expire_on_commit=False,  # commit 后 ORM 对象属性不过期，避免额外查询
            )

        elif isinstance(engine_or_session, AsyncSession):
            # 外部 Session 模式：直接使用调用方管理的 session，不持有 factory
            self._session_factory = None
            self._db_session = engine_or_session

        else:
            raise ValueError(
                "The 'engine_or_session' parameter must be an instance of "
                "sqlalchemy.ext.asyncio.AsyncEngine.",
            )

        self.session_id = session_id or "default_session"
        self.user_id = user_id or "default_user"

        # Flag to track if tables and records have been initialized
        # 延迟初始化标志：False 表示尚未创建表/user/session 记录
        self._initialized = False

    def _make_message_id(self, msg_id: str) -> str:
        """Generate a composite primary key for a message.
        
        将 Msg 原始 id 转换为数据库复合主键，格式为：
            "{user_id}-{session_id}-{msg_id}"
        
        确保跨用户、跨会话场景下 message.id 不冲突。

        Args:
            msg_id (`str`):
                The original message ID.

        Returns:
            `str`:
                The composite primary key in the format
                "{user_id}-{session_id}-{message_id}".
        """
        return f"{self.user_id}-{self.session_id}-{msg_id}"

    @property
    def session(self) -> AsyncSession:
        """Get the current database session, creating one if it doesn't exist.

        Session 获取策略：
        - 外部 Session 模式（_session_factory is None）：直接返回 _db_session；
        - 内部 Engine 模式：
          - 若 _db_session 为 None 或已失效（is_active=False）：
            创建新 session，并重置 _initialized=False（触发重新建表检查）；
          - 否则复用已有 session。

        Returns:
            `AsyncSession`:
                The current database session.

        Note:
            - If an external session was provided, it will be returned as-is
            - If using internal session factory, a new session will be created
              if the current one is None or inactive, and _initialized flag
              will be reset to ensure proper re-initialization
        """
        # External session: return as-is (managed by caller)
        if self._session_factory is None:
            return self._db_session

        # Internal session: check validity and recreate if needed
        if self._db_session is None or not self._db_session.is_active:
            self._db_session = self._session_factory()
            # Reset initialized flag when creating new session
            self._initialized = False

        return self._db_session

    async def _create_table(self) -> None:
        """Create tables in database.
        
        延迟初始化入口，所有公开方法在执行前都会调用此方法。
        
        执行步骤（仅当 _initialized=False 时）：
        1. 通过 engine.begin() 创建所有 ORM 表（create_all，幂等操作）；
        2. 查询/插入 UserTable 记录（确保 user_id 存在）；
        3. 查询/插入 SessionTable 记录（确保 session_id 存在）；
        4. 若有新记录则 commit；
        5. 设置 _initialized=True，后续调用直接跳过。
        """
        # Skip if already initialized
        if self._initialized:
            return

        # Obtain the engine first
        engine: AsyncEngine = self.session.bind

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        # Track if we need to commit
        needs_commit = False

        # Create user record if not exists
        result = await self.session.execute(
            select(self.UserTable).filter(
                self.UserTable.id == self.user_id,
            ),
        )
        user_record = result.scalar_one_or_none()

        if user_record is None:
            user_record = self.UserTable(
                id=self.user_id,
            )
            self.session.add(user_record)
            needs_commit = True

        # Create session record if not exists
        result = await self.session.execute(
            select(self.SessionTable).filter(
                self.SessionTable.id == self.session_id,
            ),
        )
        session_record = result.scalar_one_or_none()

        if session_record is None:
            session_record = self.SessionTable(
                id=self.session_id,
                user_id=self.user_id,
            )
            self.session.add(session_record)
            needs_commit = True

        # Commit once if any records were added
        if needs_commit:
            await self.session.commit()

        # Mark as initialized
        self._initialized = True

    async def get_memory(
        self,
        mark: str | None = None,
        exclude_mark: str | None = None,
        prepend_summary: bool = True,
        **kwargs: Any,
    ) -> list[Msg]:
        """Get the messages from the memory by mark (if provided). Otherwise,
        get all messages.

        SQL 查询构建逻辑（4 步渐进式过滤）：
        1. 基础过滤：WHERE session_id = ? （先按 session 缩小范围，命中索引）
        2. mark 过滤（可选）：JOIN message_mark ON id = msg_id WHERE mark = ?
        3. exclude_mark 过滤（可选）：id NOT IN (subquery with exclude_mark)
           子查询先限定在当前 session 内，避免跨会话误排除
        4. 排序：ORDER BY index （保证消息返回的插入顺序）

        若有 _compressed_summary 且 prepend_summary=True，
        将摘要包装为 Msg 前置在结果列表头部。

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

        Raises:
            `TypeError`:
                If the provided mark is not a string or None.

        Returns:
            `list[Msg]`:
                The list of messages retrieved from the storage.
        """
        # Type checks
        if mark is not None and not isinstance(mark, str):
            raise TypeError(
                f"The mark should be a string or None, but got {type(mark)}.",
            )

        if exclude_mark is not None and not isinstance(exclude_mark, str):
            raise TypeError(
                f"The exclude_mark should be a string or None, but got "
                f"{type(exclude_mark)}.",
            )

        await self._create_table()

        # Step 1: First filter by session_id to narrow down the dataset
        # This ensures the database uses the session_id index first
        base_query = select(self.MessageTable).filter(
            self.MessageTable.session_id == self.session_id,
        )

        # Step 2: Apply mark filtering if provided
        if mark:
            # Join with mark table only on the session-filtered messages
            base_query = base_query.join(
                self.MessageMarkTable,
                self.MessageTable.id == self.MessageMarkTable.msg_id,
            ).filter(
                self.MessageMarkTable.mark == mark,
            )

        # Step 3: Apply exclude_mark filtering if provided
        if exclude_mark:
            # Use a subquery to find message IDs with the exclude_mark
            # within the current session only
            exclude_subquery = (
                select(self.MessageMarkTable.msg_id)
                .filter(
                    self.MessageMarkTable.msg_id.in_(
                        select(self.MessageTable.id).filter(
                            self.MessageTable.session_id == self.session_id,
                        ),
                    ),
                    self.MessageMarkTable.mark == exclude_mark,
                )
                .scalar_subquery()
            )
            # Exclude messages whose IDs are in the subquery
            base_query = base_query.filter(
                self.MessageTable.id.notin_(exclude_subquery),
            )

        # Step 4: Order by index to maintain message order
        query = base_query.order_by(self.MessageTable.index)

        result = await self.session.execute(query)
        results = result.scalars().all()

        msgs = [Msg.from_dict(result.msg) for result in results]
        if prepend_summary and self._compressed_summary:
            return [
                Msg(
                    "user",
                    self._compressed_summary,
                    "user",
                ),
                *msgs,
            ]

        return msgs

    async def add(
        self,
        memories: Msg | list[Msg] | None,
        marks: str | list[str] | None = None,
        skip_duplicated: bool = True,
        **kwargs: Any,
    ) -> None:
        """Add message into the storage with the given mark (if provided).

        实现细节：
        1. 类型校验（memories 必须为 Msg 或 list[Msg]，marks 为 str/list[str]）；
        2. 调用 _create_table() 确保表已初始化；
        3. skip_duplicated=True 时：
           - 将 msg_id 转换为复合 ID，批量 SELECT 查询已存在的 ID；
           - 过滤掉已存在的消息；
        4. _get_next_index() 获取当前 session 的最大 index，计算起始序号；
        5. 逐条 session.add(MessageTable(...))（按 index 递增）；
        6. marks 不为空时：
           - 构建 mark_records 列表（msg_id × mark 的笛卡尔积）；
           - skip_duplicated=True 时过滤已存在的 (msg_id, mark) 组合；
           - bulk_insert_mappings 批量插入（比逐行 add 快）；
        7. await session.commit() 提交事务。

        Args:
            memories (`Msg | list[Msg] | None`):
                The message(s) to be added.
            marks (`str | list[str] | None`, optional):
                The mark(s) to associate with the message(s). If `None`, no
                mark is associated.
            skip_duplicated (`bool`, defaults to `True`):
                If `True`, skip messages with duplicate IDs that already exist
                in the storage. If `False`, raise an `IntegrityError` when
                attempting to add a message with an existing ID.

        Raises:
            `IntegrityError`:
                If a message with the same ID already exists in the storage
                and `skip_duplicated` is set to `False`.
        """
        if memories is None:
            return

        # Type checking
        if isinstance(memories, Msg):
            memories = [memories]
        elif not (
            isinstance(memories, list)
            and all(isinstance(_, Msg) for _ in memories)
        ):
            raise TypeError(
                "The 'memories' parameter must be a Msg instance or a list of "
                f"Msg instances, but got {type(memories)}.",
            )

        if isinstance(marks, str):
            marks = [marks]
        elif marks is not None and not (
            isinstance(marks, list) and all(isinstance(m, str) for m in marks)
        ):
            raise TypeError(
                "The 'marks' parameter must be a string or a list of strings, "
                f"but got {type(marks)}.",
            )

        # Create table if not exists
        await self._create_table()

        # If skip_duplicated is True, filter out existing messages
        messages_to_add = memories
        if skip_duplicated:
            existing_msg_ids = set()
            result = await self.session.execute(
                select(self.MessageTable.id).filter(
                    self.MessageTable.id.in_(
                        [self._make_message_id(m.id) for m in memories],
                    ),
                ),
            )
            existing_msg_ids = {row[0] for row in result.fetchall()}

            messages_to_add = [
                m
                for m in memories
                if self._make_message_id(m.id) not in existing_msg_ids
            ]

            # If all messages are duplicates, return early
            if not messages_to_add:
                return

        # Get the starting index once to avoid race conditions
        # 一次性获取起始 index，避免循环内多次查询引发竞态条件
        start_index = await self._get_next_index()

        # Add messages to message table
        for i, m in enumerate(messages_to_add):
            message_record = self.MessageTable(
                id=self._make_message_id(m.id),
                msg=m.to_dict(),
                session_id=self.session_id,
                index=start_index + i,   # 保证 index 连续递增
            )
            self.session.add(message_record)

        # Create mark records if marks are provided (use bulk insert)
        if marks:
            # 构建笛卡尔积：每条消息 × 每个 mark
            mark_records = [
                {"msg_id": self._make_message_id(msg.id), "mark": mark}
                for msg in messages_to_add
                for mark in marks
            ]
            if mark_records:
                if skip_duplicated:
                    # Query existing mark combinations to avoid duplicates
                    result = await self.session.execute(
                        select(
                            self.MessageMarkTable.msg_id,
                            self.MessageMarkTable.mark,
                        ),
                    )
                    existing_marks = {
                        (row[0], row[1]) for row in result.fetchall()
                    }

                    # Filter out existing mark combinations
                    mark_records = [
                        r
                        for r in mark_records
                        if (r["msg_id"], r["mark"]) not in existing_marks
                    ]

                if mark_records:
                    await self.session.run_sync(
                        lambda session: session.bulk_insert_mappings(
                            self.MessageMarkTable,
                            mark_records,
                        ),
                    )

        await self.session.commit()

    async def _get_next_index(self) -> int:
        """Get the next index for a new message in the current session.
        
        通过查询当前 session 中 index 列的最大值（MAX）来确定下一个序号。
        
        - 若 session 为空（无消息）：返回 0（从 0 开始）；
        - 若已有消息：返回 MAX(index) + 1。
        
        add() 在批量添加时只调用一次此方法，后续消息依次 start_index + i，
        避免并发时多次调用产生序号冲突。

        Returns:
            `int`:
                The next index value.
        """
        result = await self.session.execute(
            select(self.MessageTable.index)
            .filter(self.MessageTable.session_id == self.session_id)
            .order_by(self.MessageTable.index.desc())
            .limit(1),
        )
        max_index = result.scalar_one_or_none()
        return (max_index + 1) if max_index is not None else 0

    async def size(self) -> int:
        """Get the size of the messages in the storage.
        使用 COUNT(id) 聚合函数统计当前 session 内的消息总数。
        """
        result = await self.session.execute(
            select(func.count(self.MessageTable.id)).filter(
                self.MessageTable.session_id == self.session_id,
            ),
        )
        return result.scalar_one()

    async def clear(self) -> None:
        """Clear all messages from the storage.
        
        清空当前会话内所有消息和对应标签（两步操作，先删 marks 再删 messages）：
        
        步骤 1：DELETE message_mark WHERE msg_id IN (当前 session 所有消息 ID)
        步骤 2：DELETE message WHERE session_id = ?
        
        注意：不删除 SessionTable 和 UserTable 记录（保留会话/用户元数据）。
        """
        # Delete all marks for messages in this session
        await self.session.execute(
            delete(self.MessageMarkTable).where(
                self.MessageMarkTable.msg_id.in_(
                    select(self.MessageTable.id).filter(
                        self.MessageTable.session_id == self.session_id,
                    ),
                ),
            ),
        )

        # Then delete all messages
        await self.session.execute(
            delete(self.MessageTable).filter(
                self.MessageTable.session_id == self.session_id,
            ),
        )

        await self.session.commit()

    async def delete_by_mark(
        self,
        mark: str | list[str],
        **kwargs: Any,
    ) -> int:
        """Remove messages from the storage by their marks.

        实现步骤：
        1. JOIN message + message_mark，筛选当前 session 内拥有指定 mark 的消息 ID；
        2. 显式 DELETE message_mark WHERE msg_id IN (...)（先删标签记录）；
        3. DELETE message WHERE id IN (...)（再删消息体）；
        4. commit。

        Args:
            mark (`str | list[str]`):
                The mark(s) of the messages to be removed.

        Returns:
            `int`:
                The number of messages removed.
        """
        if isinstance(mark, str):
            mark = [mark]

        # First, find message IDs that have the specified marks
        query = (
            select(self.MessageTable.id)
            .join(
                self.MessageMarkTable,
                self.MessageTable.id == self.MessageMarkTable.msg_id,
            )
            .filter(
                self.MessageTable.session_id == self.session_id,
                self.MessageMarkTable.mark.in_(mark),
            )
        )

        result = await self.session.execute(query)
        msg_ids = [row[0] for row in result.all()]

        if not msg_ids:
            return 0

        # Store the count before deletion
        deleted_count = len(msg_ids)

        # Delete marks first
        await self.session.execute(
            delete(self.MessageMarkTable).filter(
                self.MessageMarkTable.msg_id.in_(msg_ids),
            ),
        )

        # Then delete the messages
        await self.session.execute(
            delete(self.MessageTable).filter(
                self.MessageTable.session_id == self.session_id,
                self.MessageTable.id.in_(msg_ids),
            ),
        )

        await self.session.commit()
        return deleted_count

    async def delete(
        self,
        msg_ids: list[str],
        **kwargs: Any,
    ) -> int:
        """Remove message(s) from the storage by their IDs.

        实现步骤：
        1. 将 msg_ids 转换为复合 ID（composite_ids）；
        2. 显式先删 message_mark 中的关联记录（跨数据库兼容性，不依赖 CASCADE）；
        3. 再删 message 表中的消息行（同时限制 session_id 防止误删其他 session）；
        4. commit，返回删除数量。

        .. note:: Although MessageMarkTable has CASCADE delete on foreign key,
         we explicitly delete marks first for reliability across all database
         engines and configurations. SQLAlchemy's bulk delete bypasses
         ORM-level cascades, and SQLite requires foreign keys to be
         explicitly enabled.

        Args:
            msg_ids (`list[str]`):
                The list of message IDs to be removed.

        Returns:
            `int`:
                The number of messages removed.
        """
        # Convert to composite keys
        composite_ids = [self._make_message_id(msg_id) for msg_id in msg_ids]

        if not composite_ids:
            return 0

        # Store the count before deletion
        deleted_count = len(composite_ids)

        # Delete related marks first (explicit cleanup for reliability)
        await self.session.execute(
            delete(self.MessageMarkTable).filter(
                self.MessageMarkTable.msg_id.in_(composite_ids),
            ),
        )

        # Then delete the messages
        await self.session.execute(
            delete(self.MessageTable).filter(
                self.MessageTable.session_id == self.session_id,
                self.MessageTable.id.in_(composite_ids),
            ),
        )

        await self.session.commit()
        return deleted_count

    async def update_messages_mark(
        self,
        new_mark: str | None,
        old_mark: str | None = None,
        msg_ids: list[str] | None = None,
    ) -> int:
        """A unified method to update marks of messages in the storage (add,
        remove, or change marks).

        统一的标签管理入口，内部根据参数组合路由到三个私有方法：

        ┌─────────────────────────────────────────────────────────────┐
        │ new_mark 不为 None && old_mark 不为 None → _replace_message_mark  │
        │   UPDATE message_mark SET mark=new_mark WHERE mark=old_mark      │
        ├─────────────────────────────────────────────────────────────┤
        │ new_mark 不为 None && old_mark 为 None   → _add_message_mark      │
        │   INSERT INTO message_mark (msg_id, mark) VALUES (...)           │
        ├─────────────────────────────────────────────────────────────┤
        │ new_mark 为 None                         → _remove_message_mark   │
        │   DELETE FROM message_mark WHERE msg_id IN (...)                  │
        │   （若 old_mark 不为 None，额外 AND mark=old_mark）               │
        └─────────────────────────────────────────────────────────────┘

        查询目标消息集合的逻辑（三个过滤条件）：
        - 基础：session_id = self.session_id（始终限定当前会话）
        - msg_ids 不为 None：id IN (composite_ids)
        - old_mark 不为 None：JOIN message_mark WHERE mark = old_mark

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

        # Type checking
        if new_mark is not None and not isinstance(new_mark, str):
            raise ValueError(
                f"The 'new_mark' parameter must be a string or None, "
                f"but got {type(new_mark)}.",
            )

        if old_mark is not None and not isinstance(old_mark, str):
            raise ValueError(
                f"The 'old_mark' parameter must be a string or None, "
                f"but got {type(old_mark)}.",
            )

        if msg_ids is not None and not (
            isinstance(msg_ids, list)
            and all(isinstance(_, str) for _ in msg_ids)
        ):
            raise ValueError(
                f"The 'msg_ids' parameter must be a list of strings or None, "
                f"but got {type(msg_ids)}.",
            )

        # First obtain the message ids that belong to this session
        query = select(self.MessageTable).filter(
            self.MessageTable.session_id == self.session_id,
        )

        # Filter by msg_ids if provided
        if msg_ids is not None:
            # Convert to composite keys
            composite_ids = [
                self._make_message_id(msg_id) for msg_id in msg_ids
            ]
            query = query.filter(self.MessageTable.id.in_(composite_ids))

        # Filter by old_mark if provided
        if old_mark is not None:
            query = query.join(
                self.MessageMarkTable,
                self.MessageTable.id == self.MessageMarkTable.msg_id,
            ).filter(self.MessageMarkTable.mark == old_mark)

        # Obtain the message records
        result = await self.session.execute(query)
        msg_ids = [str(_.id) for _ in result.scalars().all()]

        # Return early if no messages found
        if not msg_ids:
            return 0

        if new_mark:
            if old_mark:
                # Replace old_mark with new_mark（UPDATE message_mark）
                return await self._replace_message_mark(
                    msg_ids=msg_ids,
                    old_mark=old_mark,
                    new_mark=new_mark,
                )

            # Add new_mark to the messages（INSERT message_mark）
            return await self._add_message_mark(
                msg_ids=msg_ids,
                mark=new_mark,
            )

        # Remove all marks from the messages（DELETE message_mark）
        return await self._remove_message_mark(
            msg_ids=msg_ids,
            old_mark=old_mark,
        )

    async def _replace_message_mark(
        self,
        msg_ids: list[str],
        old_mark: str,
        new_mark: str,
    ) -> int:
        """Replace the old mark with the new mark for the given messages by
        updating records in the message_mark table.

        SQL：UPDATE message_mark SET mark=new_mark
             WHERE msg_id IN (...) AND mark=old_mark

        Args:
            msg_ids (`list[str]`):
                The list of message IDs to be updated.
            old_mark (`str`):
                The old mark to be replaced.
            new_mark (`str`):
                The new mark to be set.

        Returns:
            `int`:
                The number of messages updated.
        """

        await self.session.execute(
            update(self.MessageMarkTable)
            .filter(
                self.MessageMarkTable.msg_id.in_(msg_ids),
                self.MessageMarkTable.mark == old_mark,
            )
            .values(mark=new_mark),
        )
        await self.session.commit()
        return len(msg_ids)

    async def _add_message_mark(self, msg_ids: list[str], mark: str) -> int:
        """Mark the messages with the given mark by adding records to the
        message_mark table.

        SQL：INSERT INTO message_mark (msg_id, mark) VALUES (...)
        使用 bulk_insert_mappings 批量插入，比逐行 session.add() 性能更好。

        Args:
            msg_ids (`list[str]`):
                The list of message IDs to be marked.
            mark (`str`):
                The mark to be added to the messages.

        Returns:
            `int`:
                The number of messages marked.
        """
        # Use bulk insert for better performance
        mark_records = [{"msg_id": msg_id, "mark": mark} for msg_id in msg_ids]

        if mark_records:
            await self.session.run_sync(
                lambda session: session.bulk_insert_mappings(
                    self.MessageMarkTable,
                    mark_records,
                ),
            )

        await self.session.commit()
        return len(msg_ids)

    async def _remove_message_mark(
        self,
        msg_ids: list[str],
        old_mark: str | None,
    ) -> int:
        """Remove marks from the messages by deleting records from the
        message_mark table.

        SQL（old_mark 为 None）：
            DELETE FROM message_mark WHERE msg_id IN (...)

        SQL（old_mark 不为 None）：
            DELETE FROM message_mark WHERE msg_id IN (...) AND mark=old_mark

        Args:
            msg_ids (`list[str]`):
                The list of message IDs to be unmarked.
            old_mark (`str | None`):
                The old mark to be removed. If `None`, all marks will be
                removed from the messages.

        Returns:
            `int`:
                The number of messages unmarked.
        """
        delete_query = delete(self.MessageMarkTable).filter(
            self.MessageMarkTable.msg_id.in_(msg_ids),
        )

        if old_mark:
            delete_query = delete_query.filter(
                self.MessageMarkTable.mark == old_mark,
            )

        await self.session.execute(delete_query)
        await self.session.commit()
        return len(msg_ids)

    async def close(self) -> None:
        """Close the database session.
        
        关闭并置空 _db_session，同时重置 _initialized 标志。
        下次访问 session property 时会自动重建（内部模式）。
        """
        if self._db_session and self._db_session.is_active:
            await self._db_session.close()

        self._db_session = None
        self._initialized = False

    async def __aenter__(self) -> "AsyncSQLAlchemyMemory":
        """Enter the async context manager.
        支持 async with 语法，进入时返回自身：
            async with AsyncSQLAlchemyMemory(engine, ...) as memory:
                await memory.add(...)

        Returns:
            `AsyncSQLAlchemyMemory`:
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
        退出 async with 块时自动调用 close()，无论是否有异常。

        Args:
            exc_type (`type[BaseException] | None`):
                The exception type if an exception was raised.
            exc_value (`BaseException | None`):
                The exception instance if an exception was raised.
            traceback (`Any`):
                The traceback object if an exception was raised.
        """
        await self.close()
