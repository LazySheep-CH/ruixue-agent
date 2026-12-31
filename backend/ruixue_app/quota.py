"""每日对话配额。Redis 不可用时记录告警并放行，身份校验仍然生效。"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from functools import cache

from fastapi import Depends, HTTPException, status

from ruixue_app.auth import get_current_user

logger = logging.getLogger("ruixue.quota")

DAILY_LIMIT = int(os.getenv("DAILY_CHAT_QUOTA", "200"))
KEY_PREFIX = "ruixue:quota:chat"


@cache
def _redis():
    """Redis 客户端(懒加载单例)。没配 REDIS_URL 返回 None —— 配额不启用。"""
    url = os.getenv("REDIS_URL", "")
    if not url:
        return None
    import redis

    return redis.Redis.from_url(url, decode_responses=True)


def _today_key(user_id: str) -> str:
    """按 UTC 日期分桶:天然按天重置,不需要定时任务去清零。"""
    return f"{KEY_PREFIX}:{datetime.now(UTC):%Y%m%d}:{user_id}"


def consume(user_id: str) -> tuple[bool, int]:
    """按用户递增当天计数，返回是否放行和已用次数。"""
    r = _redis()
    if r is None:
        return True, 0  # 未配置 Redis:配额不启用(本地开发)
    key = _today_key(user_id)
    try:
        used = r.incr(key)
        if used == 1:
            r.expire(key, 2 * 24 * 3600)  # 首次计数时设 2 天过期,自动清理旧桶
    except Exception as e:
        logger.warning("配额计数失败(%s),本次放行", type(e).__name__)
        return True, 0
    return used <= DAILY_LIMIT, used


def enforce_quota(user_id: str = Depends(get_current_user)) -> str:
    """仅在发起模型调用的接口消耗配额。"""
    allowed, used = consume(user_id)
    if not allowed:
        logger.warning("用户 %s 超出每日配额(%d/%d)", user_id, used, DAILY_LIMIT)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"已达每日使用上限({DAILY_LIMIT} 次),请明天再试",
        )
    return user_id
