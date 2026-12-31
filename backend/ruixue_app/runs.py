"""PostgreSQL 保存运行状态和结果，Redis Stream 缓存跨进程重连所需的事件。"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import cache

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ruixue_agent.persistence.engine import get_engine
from ruixue_agent.persistence.models import RunRow

logger = logging.getLogger("ruixue.runs")

STREAM_TTL = 3600
STALE_AFTER = timedelta(minutes=15)


@cache
def _redis():
    """Redis 客户端(懒加载单例)。没配 REDIS_URL 返回 None —— 退化为不可重连。"""
    url = os.getenv("REDIS_URL", "")
    if not url:
        return None
    import redis

    return redis.Redis.from_url(url, decode_responses=True)


def _stream_key(run_id: str) -> str:
    return f"ruixue:run:{run_id}"


def publish(run_id: str, event: dict) -> None:
    """把一个事件追加到该 Run 的流里。Redis 不可用时静默跳过(不影响 agent 跑)。"""
    r = _redis()
    if r is None:
        return
    try:
        key = _stream_key(run_id)
        r.xadd(key, {"d": json.dumps(event, ensure_ascii=False)})
        r.expire(key, STREAM_TTL)
    except Exception as e:
        logger.warning("事件发布失败(%s),忽略", type(e).__name__)


def read_events(run_id: str, last_id: str = "0-0", block_ms: int = 15000):
    """阻塞读取事件。从 last_id 之后开始 —— 传 "0-0" 就是从头补发(重连场景)。

    每次返回 (事件id, 事件内容) 列表;超时返回空列表(让调用方有机会发心跳)。
    """
    r = _redis()
    if r is None:
        return []
    try:
        resp = r.xread({_stream_key(run_id): last_id}, count=100, block=block_ms)
    except Exception as e:
        logger.warning("事件读取失败(%s)", type(e).__name__)
        return []
    out = []
    for _key, entries in resp or []:
        for eid, fields in entries:
            try:
                out.append((eid, json.loads(fields["d"])))
            except Exception:
                continue
    return out


def create_run(user_id: str, thread_id: str, question: str) -> str:
    run_id = str(uuid.uuid4())
    with Session(get_engine()) as s:
        s.add(RunRow(run_id=run_id, user_id=user_id, thread_id=thread_id, question=question[:4000]))
        s.commit()
    return run_id


def finish_run(run_id: str, *, answer: str | None = None, error: str | None = None) -> None:
    """标记结束。error 必须是脱敏的短原因 —— 堆栈只进日志,不给用户看。"""
    with Session(get_engine()) as s:
        s.execute(
            update(RunRow)
            .where(RunRow.run_id == run_id)
            .values(
                status="succeeded" if error is None else "failed",
                answer=answer,
                error=error[:255] if error else None,
                finished_at=datetime.now(UTC),
            )
        )
        s.commit()


def get_run(run_id: str, user_id: str) -> RunRow | None:
    """按 run_id 取,并校验归属 —— 否则猜到别人的 run_id 就能看别人的对话(越权)。"""
    with Session(get_engine()) as s:
        return s.scalar(select(RunRow).where(RunRow.run_id == run_id, RunRow.user_id == user_id))


def reap_stale() -> int:
    """启动时清理超时后仍标记为 running 的任务。"""
    cutoff = datetime.now(UTC) - STALE_AFTER
    with Session(get_engine()) as s:
        result = s.execute(
            update(RunRow)
            .where(RunRow.status == "running", RunRow.created_at < cutoff)
            .values(
                status="failed",
                error="服务重启导致本次运行中断,请重新提问",
                finished_at=datetime.now(UTC),
            )
        )
        s.commit()
        n = result.rowcount or 0
    if n:
        logger.warning("清理了 %d 个残留的 running 运行(进程异常退出所致)", n)
    return n


# 线程池和队列按进程计数，容量测试见 docs/运维手册.md。
MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "8"))
MAX_QUEUED_RUNS = int(os.getenv("MAX_QUEUED_RUNS", "16"))

# Compose 给出 60 秒宽限期，留 15 秒写入最终状态。
SHUTDOWN_DRAIN_SECONDS = int(os.getenv("SHUTDOWN_DRAIN_SECONDS", "45"))

_executor: ThreadPoolExecutor | None = None
_inflight = 0
_inflight_lock = threading.Lock()
_shutting_down = False
_owned: set[str] = set()


class CapacityError(RuntimeError):
    """系统当前容量已满 —— 调用方应转成 503 告诉用户稍后再试。"""


def _get_executor() -> ThreadPoolExecutor:
    """取线程池,没有就建。调用方已持有 _inflight_lock。"""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_RUNS, thread_name_prefix="run")
    return _executor


def start_background(run_id: str, target, *args) -> None:
    """提交同步任务，队列已满或停机时抛出 CapacityError。"""
    global _inflight
    with _inflight_lock:
        if _shutting_down:
            raise CapacityError("服务正在重启")
        if _inflight >= MAX_CONCURRENT_RUNS + MAX_QUEUED_RUNS:
            raise CapacityError("并发已达上限")
        _inflight += 1
        _owned.add(run_id)
        pool = _get_executor()

    def _release(_future):
        """排队中的任务可能在执行前被取消，名额必须在完成回调中释放。"""
        global _inflight
        with _inflight_lock:
            _inflight -= 1
            _owned.discard(run_id)

    pool.submit(target, *args).add_done_callback(_release)


def inflight_count() -> int:
    """当前在跑 + 排队的运行数(供 /health 或排查用)。"""
    return _inflight


def shutdown(timeout: int = SHUTDOWN_DRAIN_SECONDS) -> int:
    """停止接收任务，等待在途任务结束，返回超时后标记失败的任务数。"""
    global _shutting_down, _executor
    with _inflight_lock:
        _shutting_down = True
        pool, _executor = _executor, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _inflight_lock:
            if _inflight == 0:
                logger.info("停机:在途运行已全部完成")
                return 0
        time.sleep(0.2)

    with _inflight_lock:
        stragglers = list(_owned)
    for rid in stragglers:
        try:
            finish_run(rid, error="服务重启,本次运行未能完成,请重新提问")
            publish(rid, {"type": "error", "message": "服务重启,请重新提问"})
        except Exception:
            logger.warning("停机标记运行 %s 失败", rid, exc_info=True)
    if stragglers:
        logger.warning("停机:%d 个运行超过 %ds 未完成,已标记失败", len(stragglers), timeout)
    return len(stragglers)
