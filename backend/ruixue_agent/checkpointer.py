"""用 PostgreSQL 保存跨请求的 LangGraph 会话状态。"""

import os
from functools import lru_cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from ruixue_agent.persistence.engine import database_url


@lru_cache(maxsize=1)
def get_checkpointer() -> PostgresSaver:
    """全进程共用一个 PG checkpointer(内含连接池)。首次会建好 checkpoint 表。"""
    conn_string = database_url().replace("postgresql+psycopg://", "postgresql://")

    pool = ConnectionPool(
        conninfo=conn_string,
        max_size=int(os.getenv("CHECKPOINTER_POOL_SIZE", "10")),
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        open=False,
    )
    pool.open()

    saver = PostgresSaver(pool)
    saver.setup()
    return saver
