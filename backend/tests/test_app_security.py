import pytest
from fastapi.testclient import TestClient

import ruixue_app.auth as auth
from ruixue_app.main import app

client = TestClient(app)
_TEST_KEY = "test-key-alice"
_GOOD_KEY = {"X-API-Key": _TEST_KEY}


@pytest.fixture(autouse=True)
def _inject_api_key(monkeypatch):
    monkeypatch.setattr(auth, "API_KEYS", {_TEST_KEY: "alice"})


def test_missing_api_key_returns_401():
    resp = client.post("/chat", json={"thread_id": "t1", "message": "你好"})
    assert resp.status_code == 401


def test_wrong_api_key_returns_401():
    resp = client.post(
        "/chat",
        headers={"X-API-Key": "wrong-key-123"},
        json={"thread_id": "t1", "message": "你好"},
    )
    assert resp.status_code == 401


def test_message_too_long_returns_422():
    resp = client.post(
        "/chat",
        headers=_GOOD_KEY,
        json={"thread_id": "t1", "message": "字" * 2001},
    )
    assert resp.status_code == 422


def test_thread_id_too_long_returns_422():
    resp = client.post(
        "/chat",
        headers=_GOOD_KEY,
        json={"thread_id": "x" * 65, "message": "你好"},
    )
    assert resp.status_code == 422


def test_valid_input_reaches_agent_and_returns_200(monkeypatch):
    from langchain_core.messages import AIMessage

    class FakeAgent:
        def invoke(self, state, config):
            assert config["configurable"]["thread_id"] == "alice:t1"
            return {"messages": [AIMessage(content="这是替身返回的测试答案")]}

    monkeypatch.setattr(app.state, "agent", FakeAgent(), raising=False)
    resp = client.post(
        "/chat",
        headers=_GOOD_KEY,
        json={"thread_id": "t1", "message": "你好"},
    )
    assert resp.status_code == 200
    assert resp.json()["answer"] == "这是替身返回的测试答案"
