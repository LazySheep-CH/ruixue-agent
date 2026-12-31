"""网页使用 Bearer 令牌，脚本使用 X-API-Key。两者同时出现时优先校验令牌。"""

from __future__ import annotations

import os

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from ruixue_app.security.tokens import TokenError, decode_access_token


def _load_api_keys() -> dict[str, str]:
    # 格式为 key1:user1,key2:user2。
    raw = os.getenv("RUIXUE_API_KEYS", "")
    keys: dict[str, str] = {}
    for item in raw.split(","):
        if ":" in item:
            k, _, u = item.partition(":")
            if k.strip() and u.strip():
                keys[k.strip()] = u.strip()
    return keys


API_KEYS = _load_api_keys()

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer = HTTPBearer(auto_error=False)

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="未登录或凭证无效",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_current_user(
    bearer: HTTPAuthorizationCredentials | None = Depends(_bearer),
    api_key: str | None = Security(_api_key_header),
) -> str:
    """FastAPI 依赖:校验凭证,返回 user_id(字符串)。失败抛 401。"""
    if bearer is not None and bearer.credentials:
        try:
            payload = decode_access_token(bearer.credentials)
        except TokenError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(e),
                headers={"WWW-Authenticate": "Bearer"},
            ) from e
        return f"u{payload['sub']}"  # 加前缀,避免与 API Key 的用户名撞车

    if api_key and api_key in API_KEYS:
        return API_KEYS[api_key]

    raise _UNAUTHORIZED
