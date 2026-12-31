"""共享 PostgreSQL 测试连接。"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from ruixue_agent.persistence.engine import get_engine


def _pg_alive() -> bool:
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def pg_available() -> bool:
    return _pg_alive()


@pytest.fixture
def session(pg_available):
    """每个测试独立开启事务，结束后回滚。"""
    if not pg_available:
        pytest.skip("PostgreSQL 没起(docker compose up -d postgres)")

    conn = get_engine().connect()
    trans = conn.begin()
    sess = Session(bind=conn)
    try:
        yield sess
    finally:
        sess.close()
        trans.rollback()  # ← 关键:无论测试成功失败,数据都不落库
        conn.close()
