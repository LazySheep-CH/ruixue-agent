"""瑞雪主助手的模型、工具和中间件。"""

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
)

from ruixue_agent.agents.middlewares import (
    MemoryRecallMiddleware,
    PromptInjectionGuardMiddleware,
    SkillInjectionMiddleware,
    TimingLoggingMiddleware,
    ToolErrorHandlingMiddleware,
)
from ruixue_agent.agents.prompt import SYSTEM_PROMPT
from ruixue_agent.checkpointer import get_checkpointer
from ruixue_agent.mcp import load_mcp_tools
from ruixue_agent.models import create_model
from ruixue_agent.subagents import delegate_to_expert
from ruixue_agent.tools import get_tools

MAX_MODEL_CALLS_PER_RUN = 25
MAX_MODEL_CALLS_PER_THREAD = 200
SUMMARIZE_AT_TOKENS = 50_000
KEEP_RECENT_MESSAGES = 20
REQUIRE_APPROVAL_TOOLS = ["delegate_to_expert"]

_DEFAULT_CKPT = object()


def create_ruixue_agent(
    model_name: str = "deepseek-v4-pro",
    summary_model_name: str = "deepseek-v4-flash",
    require_approval: bool = False,
    checkpointer=_DEFAULT_CKPT,
    **model_overrides,
):
    """默认使用 PostgreSQL 持久化会话。评测可传内存存储或显式传 None。"""
    model = create_model(model_name, **model_overrides)

    tools = [*get_tools(), delegate_to_expert, *load_mcp_tools()]

    return create_agent(
        model,
        tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=(get_checkpointer() if checkpointer is _DEFAULT_CKPT else checkpointer),
        middleware=_build_middleware(summary_model_name, require_approval),
    )


def _build_middleware(summary_model_name: str, require_approval: bool) -> list:
    chain = [
        # 在摘要模型接触用户原文前检查输入。
        PromptInjectionGuardMiddleware(),
        SkillInjectionMiddleware(),
        MemoryRecallMiddleware(),
        ModelCallLimitMiddleware(
            run_limit=MAX_MODEL_CALLS_PER_RUN,
            thread_limit=MAX_MODEL_CALLS_PER_THREAD,
            exit_behavior="end",
        ),
        SummarizationMiddleware(
            model=create_model(summary_model_name),
            trigger=("tokens", SUMMARIZE_AT_TOKENS),
            keep=("messages", KEEP_RECENT_MESSAGES),
        ),
        ModelRetryMiddleware(max_retries=2, initial_delay=1.0, backoff_factor=2.0, jitter=True),
    ]
    if require_approval:
        chain.append(
            HumanInTheLoopMiddleware(
                interrupt_on=dict.fromkeys(REQUIRE_APPROVAL_TOOLS, True),
                description_prefix="该操作会启动子智能体(成本较高),需要你确认",
            )
        )
    chain += [
        # 计时放在错误处理外层，失败调用也计入耗时。
        TimingLoggingMiddleware(),
        ToolErrorHandlingMiddleware(),
    ]
    return chain
