"""先将密码预哈希为固定长度，再用 bcrypt 存储。"""

from __future__ import annotations

import base64
import hashlib

import bcrypt


def _prehash(password: str) -> bytes:
    """sha256 预哈希 → base64,固定 44 字节,绕开 bcrypt 的 72 字节截断。"""
    return base64.b64encode(hashlib.sha256(password.encode("utf-8")).digest())


def hash_password(password: str) -> str:
    """把明文密码变成可入库的哈希串(含盐)。"""
    return bcrypt.hashpw(_prehash(password), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    """校验密码。用 bcrypt.checkpw —— 它是常数时间比较,防时序攻击。"""
    try:
        return bcrypt.checkpw(_prehash(password), hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False
