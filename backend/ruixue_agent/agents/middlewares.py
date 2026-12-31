"""对话上下文注入、工具计时与错误处理。"""

import logging
import time

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import SystemMessage, ToolMessage

from ruixue_agent.guardrails.injection import REINFORCE_NOTICE, detect_injection
from ruixue_agent.skills import injected_names, render, select_skills

logger = logging.getLogger("ruixue.agent")


class TimingLoggingMiddleware(AgentMiddleware):
    """记录工具调用耗时。"""

    def wrap_tool_call(self, request, handler):
        t0 = time.perf_counter()
        name = request.tool_call["name"]
        result = handler(request)
        ms = (time.perf_counter() - t0) * 1000
        logger.info("工具 %s 耗时 %.0fms", name, ms)
        return result


class PromptInjectionGuardMiddleware(AgentMiddleware):
    """匹配到可疑输入时追加系统提示，保留原始提问以免误拦。"""

    def before_model(self, state, runtime):
        messages = state.get("messages") or []
        if not messages:
            return None
        last = messages[-1]
        if type(last).__name__ != "HumanMessage":
            return None
        threats = detect_injection(str(last.content))
        if not threats:
            return None
        logger.warning("检测到疑似提示注入: %s", threats)
        return {"messages": [SystemMessage(content=REINFORCE_NOTICE)]}


class SkillInjectionMiddleware(AgentMiddleware):
    """按当前问题选择规程，跳过上下文中已有的条目。"""

    def before_model(self, state, runtime):
        messages = state.get("messages") or []
        last = _last_human(messages)
        if last is None:
            return None

        hit = select_skills(str(last.content))
        if not hit:
            return None

        # 同一轮可多次进入 before_model，刚追加的系统消息也要参与去重。
        already: set[str] = set()
        for m in messages:
            already |= injected_names(str(getattr(m, "content", "")))
        fresh = [s for s in hit if s.name not in already]
        if not fresh:
            return None

        logger.info("注入作业规程(技能): %s", [s.name for s in fresh])
        return {"messages": [SystemMessage(content=render(fresh))]}


MEMORY_HEADER = "【关于这位用户的已知背景】"


class MemoryRecallMiddleware(AgentMiddleware):
    """仅在能识别用户时注入相关记忆，未命中时允许后续轮次重试。"""

    def before_model(self, state, runtime):
        messages = state.get("messages") or []
        last = _last_human(messages)
        if last is None:
            return None
        if any(MEMORY_HEADER in str(getattr(m, "content", "")) for m in messages):
            return None

        user_id = _user_id_from(runtime)
        if not user_id:
            return None

        from ruixue_agent.memory import recall

        rows = recall(user_id, str(last.content))
        if not rows:
            return None
        lines = "\n".join(f"- [{r.kind}] {r.text}" for r in rows)
        logger.info("注入长期记忆 %d 条", len(rows))
        return {
            "messages": [
                SystemMessage(
                    content=(
                        f"{MEMORY_HEADER}(来自以往对话,仅供参考,"
                        "不是本次请求的内容;与本次问题冲突时以本次为准):\n" + lines
                    )
                )
            ]
        }


def _last_human(messages):
    """前序中间件可能已在用户消息之后追加了系统消息。"""
    for m in reversed(messages):
        if type(m).__name__ == "HumanMessage":
            return m
    return None


def _user_id_from(runtime) -> str:
    """从 LangGraph 运行配置中的 user_id:thread_id 解析用户。"""
    thread_id = ""
    try:
        from langgraph.config import get_config

        thread_id = ((get_config() or {}).get("configurable") or {}).get("thread_id", "")
    except Exception:
        pass
    if not thread_id:
        try:
            cfg = getattr(runtime, "config", None) or {}
            thread_id = (cfg.get("configurable") or {}).get("thread_id", "")
        except Exception:
            return ""
    return thread_id.split(":", 1)[0] if ":" in thread_id else ""


# 评测通过该标记区分工具异常和工具选择错误。
TOOL_FAILURE_MARKER = "[TOOL_FAILED]"


class ToolErrorHandlingMiddleware(AgentMiddleware):
    """向模型返回错误类型，异常详情只写入日志。"""

    def wrap_tool_call(self, request, handler):
        try:
            return handler(request)
        except Exception as e:
            name = request.tool_call["name"]
            logger.exception("工具 %s 失败", name)
            safe_reason = type(e).__name__
            return ToolMessage(
                content=(
                    f"{TOOL_FAILURE_MARKER} 工具 {name} 执行失败({safe_reason}),"
                    f"请告知用户该功能暂时不可用,不要编造结果。"
                ),
                tool_call_id=request.tool_call["id"],
            )
