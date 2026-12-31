"""不依赖 Redis 或数据库的 SSE 协议测试。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk, ToolMessage

from ruixue_app import auth, runs, streaming
from ruixue_app.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "API_KEYS", {"stream-key": "alice"})
    return TestClient(app, headers={"X-API-Key": "stream-key"})


def frames(response):
    assert response.status_code == 200
    assert response.headers["x-accel-buffering"] == "no"
    assert "no-transform" in response.headers["cache-control"]
    return [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]


def test_start_stream_replays_early_events(client, monkeypatch):
    agent = object()
    monkeypatch.setattr(app.state, "agent", agent, raising=False)
    create = Mock(return_value="r1")
    start = Mock()
    read = Mock(
        side_effect=[[], [("1-0", {"type": "answer", "text": "地膜"})], [("2-0", {"type": "done"})]]
    )
    monkeypatch.setattr(runs, "create_run", create)
    monkeypatch.setattr(runs, "start_background", start)
    monkeypatch.setattr(runs, "read_events", read)
    response = client.post("/chat/stream", json={"thread_id": "t1", "message": "选膜"})

    create.assert_called_once_with("alice", "alice:t1", "选膜")
    start.assert_called_once_with("r1", streaming.execute_run, agent, "r1", "alice:t1", "选膜")
    assert frames(response) == [
        {"type": "run", "run_id": "r1"},
        {"type": "answer", "text": "地膜"},
        {"type": "done"},
    ]
    assert [call.kwargs["last_id"] for call in read.call_args_list] == ["0-0", "0-0", "1-0"]


@pytest.mark.parametrize("suffix", ["", "/stream", "/report.pdf"])
def test_unknown_or_foreign_run_returns_404(client, monkeypatch, suffix):
    lookup = Mock(return_value=None)
    monkeypatch.setattr(runs, "get_run", lookup)
    assert client.get(f"/chat/runs/r1{suffix}").status_code == 404
    lookup.assert_called_once_with("r1", "alice")


def test_finished_run_uses_saved_answer(client, monkeypatch):
    row = SimpleNamespace(status="succeeded", answer="90 公斤")
    monkeypatch.setattr(runs, "get_run", lambda *_: row)
    assert frames(client.get("/chat/runs/r1/stream")) == [
        {"type": "answer", "text": "90 公斤"},
        {"type": "done"},
    ]


def test_tool_output_is_not_part_of_saved_answer(monkeypatch):
    agent = Mock()
    agent.stream.return_value = [
        (ToolMessage(content="原始数据", name="calc", tool_call_id="c1"), {}),
        (AIMessageChunk(content="90", additional_kwargs={"reasoning_content": "计算"}), {}),
        (AIMessageChunk(content=" 公斤"), {}),
    ]
    finish = Mock()
    events = []
    monkeypatch.setattr(runs, "finish_run", finish)
    monkeypatch.setattr(runs, "publish", lambda _, event: events.append(event))
    monkeypatch.setattr(streaming, "_remember", Mock(side_effect=RuntimeError))
    streaming.execute_run(agent, "r1", "alice:t1", "用量")
    finish.assert_called_once_with("r1", answer="90 公斤")
    assert [e["type"] for e in events] == ["tool_end", "thinking", "answer", "answer", "done"]
