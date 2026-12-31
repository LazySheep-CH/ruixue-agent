"""内置工具注册表。"""

from langchain_core.tools import BaseTool

from ruixue_agent.tools.calc import estimate_film_usage
from ruixue_agent.tools.dataset import describe_dataset
from ruixue_agent.tools.environment import get_environment_tools
from ruixue_agent.tools.optimize import get_optimize_tools
from ruixue_agent.tools.predictor import get_predictor_tools
from ruixue_agent.tools.rag import search_knowledge
from ruixue_agent.tools.web import get_web_tools


def get_tools() -> list[BaseTool]:
    """返回主助手的基础工具，委派和 MCP 工具由 builder 追加。"""
    return [
        estimate_film_usage,
        search_knowledge,
        *get_environment_tools(),
        *get_predictor_tools(),
        *get_optimize_tools(),
        *get_web_tools(),
        describe_dataset,
    ]
