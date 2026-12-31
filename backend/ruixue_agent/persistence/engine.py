"""PostgreSQL 连接配置与进程内连接池。"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine

_DOCKER_ENV = Path(__file__).resolve().parents[3] / "docker" / ".env"


def database_url() -> str:
    """容器内优先使用环境变量，本机开发从 docker/.env 读取。"""
    load_dotenv(_DOCKER_ENV)
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    db = os.environ["POSTGRES_DB"]

    # Compose 只绑定 IPv4 回环地址，避免 Windows 先尝试 ::1 超时。
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    port = os.getenv("POSTGRES_PORT", "5432") if host in ("localhost", "127.0.0.1") else "5432"
    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{db}"


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """每个 worker 独立维护连接池，连接按需创建。"""
    return create_engine(
        database_url(),
        pool_size=int(os.getenv("DB_POOL_SIZE", "10")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "10")),
        pool_timeout=10,
        pool_recycle=1800,
        pool_pre_ping=True,
        echo=False,
    )
