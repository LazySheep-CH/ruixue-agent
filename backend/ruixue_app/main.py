"""FastAPI 应用入口。"""

import asyncio
import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy import text

from ruixue_agent.agents import create_ruixue_agent
from ruixue_agent.persistence import engine
from ruixue_app import mcp_server, metrics, runs
from ruixue_app.auth import get_current_user
from ruixue_app.observability import RequestIdMiddleware, configure_logging
from ruixue_app.routes import auth, chat, datasets, knowledge

configure_logging()
logger = logging.getLogger("ruixue.app")
_mcp = mcp_server.build_server()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = create_ruixue_agent()
    runs.reap_stale()
    try:
        from ruixue_agent.memory.store import ensure_collection

        ensure_collection()
    except Exception:
        logger.warning("记忆库初始化失败，长期记忆暂不可用", exc_info=True)

    # FastAPI 不会自动启动挂载的 MCP 子应用的会话管理器。
    async with AsyncExitStack() as stack:
        if _mcp is not None:
            await stack.enter_async_context(_mcp.session_manager.run())
        yield

    # 等待后台任务时，事件循环仍需向客户端发送剩下的 SSE 事件。
    await asyncio.to_thread(runs.shutdown)


app = FastAPI(title="瑞雪地膜智能助手", lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(
        ","
    )
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)

app.state.limiter = chat.limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(datasets.router)
app.include_router(knowledge.router)

if _mcp is not None:
    # 挂载的子应用不经过 FastAPI 依赖注入，需单独校验身份。
    app.mount(mcp_server.MOUNT_PATH, mcp_server.AuthGate(_mcp.streamable_http_app()))


@app.exception_handler(Exception)
async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("未处理异常: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "服务器内部错误，请稍后重试"})


@app.get("/health")
def health():
    """检查进程是否响应。"""
    return {"status": "ok"}


@app.get("/metrics")
def prometheus_metrics(user_id: str = Depends(get_current_user)) -> Response:
    """导出 Prometheus 指标。"""
    return Response(content=metrics.render(), media_type="text/plain; version=0.0.4")


@app.get("/health/ready")
def health_ready():
    """检查 PostgreSQL 是否可用。"""
    try:
        with engine.get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"status": "ready"}
    except Exception:
        logger.exception("就绪检查失败，无法连接数据库")
        return JSONResponse(status_code=503, content={"status": "not_ready"})
