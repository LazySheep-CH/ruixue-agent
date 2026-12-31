import logging
import os

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from langgraph.types import Command
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address

from ruixue_agent.persistence.models import RunRow
from ruixue_app import report, runs
from ruixue_app.auth import get_current_user
from ruixue_app.quota import enforce_quota
from ruixue_app.streaming import execute_run, replay_result, stream_run

router = APIRouter(prefix="/chat", tags=["对话"])


def _rate_key(request: Request) -> str:
    return request.headers.get("X-API-Key") or get_remote_address(request)


_redis_url = os.getenv("REDIS_URL")
if not _redis_url:
    logging.getLogger("ruixue.app").warning("未配置 REDIS_URL，限流计数仅在当前进程内有效")
limiter = Limiter(key_func=_rate_key, storage_uri=_redis_url or "memory://")


class ChatRequest(BaseModel):
    thread_id: str = Field(..., max_length=64)
    message: str = Field(..., max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    pending: list[dict] | None = None


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., max_length=64)
    approve: bool = Field(..., description="True=批准执行,False=拒绝")


def _to_response(result: dict) -> ChatResponse:
    interrupts = result.get("__interrupt__")
    if interrupts:
        requests = interrupts[0].value.get("action_requests", [])
        return ChatResponse(
            answer="",
            pending=[{"tool": r.get("name"), "args": r.get("args")} for r in requests],
        )
    return ChatResponse(answer=result["messages"][-1].content)


@router.post("")
@limiter.limit("20/minute")
def chat(request: Request, req: ChatRequest, user_id: str = Depends(enforce_quota)) -> ChatResponse:
    config = {"configurable": {"thread_id": f"{user_id}:{req.thread_id}"}}
    state = {"messages": [{"role": "user", "content": req.message}]}
    return _to_response(request.app.state.agent.invoke(state, config=config))


@router.post("/resume")
@limiter.limit("20/minute")
def chat_resume(
    request: Request, req: ResumeRequest, user_id: str = Depends(enforce_quota)
) -> ChatResponse:
    """批准或拒绝当前会话中待确认的工具调用。"""
    config = {"configurable": {"thread_id": f"{user_id}:{req.thread_id}"}}
    decision = "approve" if req.approve else "reject"
    command = Command(resume={"decisions": [{"type": decision}]})
    return _to_response(request.app.state.agent.invoke(command, config=config))


@router.post("/stream")
@limiter.limit("20/minute")
def chat_stream(request: Request, req: ChatRequest, user_id: str = Depends(enforce_quota)):
    """后台执行对话，客户端可凭首帧返回的 run_id 重连。"""
    thread_id = f"{user_id}:{req.thread_id}"
    run_id = runs.create_run(user_id, thread_id, req.message)
    try:
        runs.start_background(
            run_id, execute_run, request.app.state.agent, run_id, thread_id, req.message
        )
    except runs.CapacityError:
        runs.finish_run(run_id, error="系统繁忙,请稍后重试")
        raise HTTPException(status_code=503, detail="当前请求过多,请稍后重试") from None
    return stream_run(run_id)


def _owned_run(run_id: str, user_id: str) -> RunRow:
    row = runs.get_run(run_id, user_id)
    if row is None:
        raise HTTPException(status_code=404, detail="运行不存在")
    return row


@router.get("/runs/{run_id}")
def get_run_status(run_id: str, user_id: str = Depends(get_current_user)) -> dict:
    row = _owned_run(run_id, user_id)
    return {
        "run_id": row.run_id,
        "status": row.status,
        "question": row.question,
        "answer": row.answer,
        "error": row.error,
    }


@router.get("/runs/{run_id}/report.pdf")
def download_run_report(run_id: str, user_id: str = Depends(get_current_user)):
    row = _owned_run(run_id, user_id)
    data = report.ReportData(
        run_id=row.run_id,
        question=row.question,
        answer=row.answer or "",
        created_at=row.created_at,
        status=row.status,
    )
    return Response(
        content=report.render_pdf(data),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{report.filename_for(data)}"'},
    )


@router.get("/runs/{run_id}/stream")
def resume_run_stream(run_id: str, user_id: str = Depends(get_current_user)):
    """进行中的任务从头重放，已结束的任务直接返回存档结果。"""
    row = _owned_run(run_id, user_id)
    if row.status == "running":
        return stream_run(run_id)
    return replay_result(row.answer or row.error or "")
