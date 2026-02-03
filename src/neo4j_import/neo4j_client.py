"""Neo4j 连接管理客户端。

提供连接池管理、会话管理和基础 CRUD 操作。
"""

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator, Iterator

from neo4j import Driver, GraphDatabase, Session


@dataclass
class Neo4jConfig:
    """Neo4j 连接配置。"""

    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password: str = ""
    database: str = "neo4j"
    max_pool_size: int = 50

    @classmethod
    def from_env(cls) -> "Neo4jConfig":
        """从环境变量加载配置。"""
        return cls(
            uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            username=os.getenv("NEO4J_USERNAME", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", ""),
            database=os.getenv("NEO4J_DATABASE", "neo4j"),
        )


class Neo4jClient:
    """Neo4j 数据库客户端。

    支持上下文管理器模式，自动处理连接生命周期。

    Example:
        with Neo4jClient(config) as client:
            client.execute_write("CREATE (n:Node {name: $name})", {"name": "test"})
    """

    def __init__(self, config: Neo4jConfig | None = None) -> None:
        self._config = config or Neo4jConfig.from_env()
        self._driver: Driver | None = None

    def connect(self) -> "Neo4jClient":
        """建立数据库连接。"""
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self._config.uri,
                auth=(self._config.username, self._config.password),
                max_connection_pool_size=self._config.max_pool_size,
            )
        return self

    def close(self) -> None:
        """关闭数据库连接。"""
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __enter__(self) -> "Neo4jClient":
        return self.connect()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def driver(self) -> Driver:
        """获取底层驱动实例。"""
        if self._driver is None:
            raise RuntimeError("Neo4j 客户端未连接，请先调用 connect()")
        return self._driver

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """创建数据库会话。"""
        session = self.driver.session(database=self._config.database)
        try:
            yield session
        finally:
            session.close()

    def execute_write(
        self,
        cypher: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """执行写入操作。

        Args:
            cypher: Cypher 查询语句
            parameters: 查询参数

        Returns:
            查询结果记录列表
        """
        def _work(tx: Any) -> list[dict[str, Any]]:
            result = tx.run(cypher, parameters or {})
            return [record.data() for record in result]

        with self.session() as session:
            return session.execute_write(_work)

    def execute_read(
        self,
        cypher: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """执行只读查询。

        Args:
            cypher: Cypher 查询语句
            parameters: 查询参数

        Returns:
            查询结果记录列表
        """
        def _work(tx: Any) -> list[dict[str, Any]]:
            result = tx.run(cypher, parameters or {})
            return [record.data() for record in result]

        with self.session() as session:
            return session.execute_read(_work)

    def verify_connection(self) -> bool:
        """验证数据库连接是否正常。"""
        try:
            result = self.execute_read("RETURN 1 AS test")
            return len(result) == 1 and result[0].get("test") == 1
        except Exception:
            return False


if __name__ == "__main__":
    from dotenv import load_dotenv
    from pathlib import Path

    project_root = Path(__file__).parent.parent.parent
    load_dotenv(project_root / ".env")

    config = Neo4jConfig.from_env()
    print(f"连接配置: {config.uri}, 用户: {config.username}, 数据库: {config.database}")

    with Neo4jClient(config) as client:
        if client.verify_connection():
            print("连接成功")
        else:
            print("连接失败")
