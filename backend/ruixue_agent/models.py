import importlib

from langchain_core.language_models import BaseChatModel

from ruixue_agent.config import load_config

DEFAULT_TIMEOUT_SECONDS = 60


def create_model(name: str, **overrides) -> BaseChatModel:
    """按名称加载模型，调用方可覆盖配置中的参数。"""
    models = load_config()["models"]
    model = next((item for item in models if item["name"] == name), None)
    if model is None:
        available = ", ".join(item["name"] for item in models)
        raise ValueError(f"未配置模型 {name}，可选模型为 {available}")

    module_name, class_name = model["class"].split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    params = {
        "model": model["model"],
        "base_url": model["base_url"],
        "api_key": model["api_key"],
        "timeout": model.get("timeout", DEFAULT_TIMEOUT_SECONDS),
        # 由 ModelRetryMiddleware 统一重试，避免与 SDK 的重试次数相乘。
        "max_retries": 0,
    }
    for key in ("temperature", "extra_body", "model_kwargs"):
        if key in model:
            params[key] = model[key]
    return cls(**{**params, **overrides})
