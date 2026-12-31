import pytest

from ruixue_agent import models


@pytest.fixture
def model(monkeypatch):
    config = {
        "name": "local",
        "class": "builtins:dict",
        "model": "qwen3",
        "base_url": "http://localhost:8100/v1",
        "api_key": "test",
    }
    monkeypatch.setattr(models, "load_config", lambda: {"models": [config]})
    return config


def test_unknown_model_lists_available_names(model):
    with pytest.raises(ValueError, match="missing.*local"):
        models.create_model("missing")


def test_omitted_temperature_uses_provider_default(model):
    params = models.create_model("local")
    assert "temperature" not in params
    assert params["timeout"] == models.DEFAULT_TIMEOUT_SECONDS
    assert params["max_retries"] == 0


def test_overrides_do_not_mutate_provider_config(model):
    model.update(
        temperature=0.8, timeout=600, extra_body={"chat_template_kwargs": {"enable_thinking": True}}
    )
    params = models.create_model("local", temperature=0)
    assert params["extra_body"] == model["extra_body"]
    assert params["temperature"] == 0
    assert params["timeout"] == 600
    assert model["temperature"] == 0.8
