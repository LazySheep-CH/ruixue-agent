"""JWT 访问令牌。生产环境需给所有 worker 配置相同的 RUIXUE_JWT_SECRET。"""

from __future__ import annotations

import os
import secrets
from datetime import UTC, datetime, timedelta

import jwt

ALGORITHM = "HS256"
TOKEN_TTL_DAYS = int(os.getenv("RUIXUE_TOKEN_TTL_DAYS", "7"))

_SECRET = os.getenv("RUIXUE_JWT_SECRET") or secrets.token_urlsafe(32)


class TokenError(Exception):
    """令牌无效/过期。"""


def create_access_token(user_id: int, username: str) -> str:
    """签发访问令牌。sub=用户ID(JWT 标准字段),exp=过期时间(库会自动校验)。"""
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "username": username,
        "iat": now,
        "exp": now + timedelta(days=TOKEN_TTL_DAYS),
    }
    return jwt.encode(payload, _SECRET, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    """校验并解析令牌;失败抛 TokenError(不泄露具体原因给外部)。"""
    try:
        payload = jwt.decode(token, _SECRET, algorithms=[ALGORITHM])
    except jwt.ExpiredSignatureError as e:
        raise TokenError("登录已过期,请重新登录") from e
    except jwt.InvalidTokenError as e:
        raise TokenError("登录凭证无效") from e

    if "sub" not in payload:
        raise TokenError("登录凭证无效")
    return payload
