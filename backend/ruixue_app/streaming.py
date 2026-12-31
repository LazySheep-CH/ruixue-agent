"""后台任务将模型输出写入 Redis Stream，SSE 客户端独立读取和重放。"""

import json
import logging
from collections.abc import Iterator

from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk, ToolMessage

from ruixue_app import runs

logger = logging.getLogger("ruixue.app")

# nginx 缓冲或代理层压缩都会让多帧 SSE 合并到最后才发出。
_SSE_HEADERS = {
    "X-Accel-Buffering": "no",
    "Cache-Control": "no-cache, no-transform",
}


def execute_run(agent, run_id: str, thread_id: str, message: str) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    announced: set[str] = set()
    answer_parts: list[str] = []
    try:
        for chunk, _meta in agent.stream(
            {"messages": [{"role": "user", "content": message}]},
            config=config,
            stream_mode="messages",
        ):
            if isinstance(chunk, ToolMessage):
                runs.publish(run_id, {"type": "tool_end", "name": chunk.name or ""})
                continue
            if not isinstance(chunk, AIMessageChunk):
                continue
            for call in chunk.tool_call_chunks or []:
                name = call.get("name")
                if name and name not in announced:
                    announced.add(name)
                    runs.publish(run_id, {"type": "tool_start", "name": name})
            if reasoning := chunk.additional_kwargs.get("reasoning_content"):
                runs.publish(run_id, {"type": "thinking", "text": reasoning})
            if chunk.content:
                answer_parts.append(str(chunk.content))
                runs.publish(run_id, {"type": "answer", "text": chunk.content})
    except Exception as exc:
        logger.exception("运行 %s 失败", run_id)
        runs.finish_run(run_id, error=f"运行失败({type(exc).__name__})")
        runs.publish(run_id, {"type": "error", "text": "生成失败,请重试"})
        runs.publish(run_id, {"type": "done"})
        return

    answer = "".join(answer_parts)
    runs.finish_run(run_id, answer=answer)
    runs.publish(run_id, {"type": "done"})

    # 先结束响应。记忆抽取失败不改变已经落库的运行状态。
    try:
        _remember(thread_id, message, answer, run_id)
    except Exception:
        logger.warning("长期记忆写入失败", exc_info=True)


def _remember(thread_id: str, question: str, answer: str, run_id: str) -> None:
    user_id, separator, _ = thread_id.partition(":")
    if not separator or not user_id or not answer.strip():
        return
    from ruixue_agent.memory import remember
    from ruixue_agent.memory.extract import extract_facts

    facts = extract_facts(question, answer)
    if facts:
        count = remember(user_id, facts, run_id=run_id)
        logger.info("run=%s 新增长期记忆 %d 条", run_id, count)


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _events(run_id: str) -> Iterator[str]:
    yield _sse({"type": "run", "run_id": run_id})
    # 初次订阅也要从头读，后台线程可能已经发出了第一批事件。
    last = "0-0"
    idle = 0
    while True:
        events = runs.read_events(run_id, last_id=last, block_ms=5000)
        if not events:
            idle += 1
            if idle > 24:
                yield _sse({"type": "error", "text": "运行超时"})
                return
            yield ": keepalive\n\n"
            continue
        idle = 0
        for event_id, event in events:
            last = event_id
            yield _sse(event)
            if event.get("type") == "done":
                return


def stream_run(run_id: str) -> StreamingResponse:
    return StreamingResponse(_events(run_id), media_type="text/event-stream", headers=_SSE_HEADERS)


def replay_result(text: str) -> StreamingResponse:
    events = [_sse({"type": "answer", "text": text}), _sse({"type": "done"})]
    return StreamingResponse(iter(events), media_type="text/event-stream", headers=_SSE_HEADERS)
