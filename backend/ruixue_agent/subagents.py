"""专家使用独立工具集，不继承主会话历史，也不能继续委派。"""

import logging
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache

from langchain.agents import create_agent
from langchain_core.tools import tool

from ruixue_agent.models import create_model
from ruixue_agent.tools.dataset import (
    check_dataset_against_standard,
    compare_dataset_with_model,
    describe_dataset,
    detect_dataset_outliers,
)
from ruixue_agent.tools.environment import (
    get_climate_info,
    get_soil_info,
    get_weather_forecast,
)
from ruixue_agent.tools.optimize import screen_film_recipes
from ruixue_agent.tools.predictor import predict_by_location
from ruixue_agent.tools.rag import search_knowledge

logger = logging.getLogger("ruixue.subagent")

_EXPERTS: dict[str, dict] = {
    "文献检索专家": {
        "description": "深挖文献与标准条文:需要多轮检索、汇总多篇资料、给出处引用时派它",
        "tools": [search_knowledge],
        "prompt": (
            "你是地膜领域的文献检索专家。只依据检索到的材料回答,"
            "标注出处,数字与原文一致,材料不足就说不足,绝不编造。"
        ),
    },
    "配方优化专家": {
        "description": "为某地某作物推荐配方:要批量对比候选配方、权衡三大性能并给取舍理由时派它",
        "tools": [screen_film_recipes, get_soil_info, get_climate_info, search_knowledge],
        "prompt": (
            "你是地膜配方选型专家。任务:结合当地环境,为用户的作物场景推荐合适的"
            "生物降解地膜配方(PBAT/PLA 比例与厚度)。\n"
            "工作方法:\n"
            "1. 先用 screen_film_recipes 拿到候选配方在当地的三大性能对比表"
            "(天数取作物生育期,如棉花约150天、玉米约120天);必要时查土壤/气候佐证。\n"
            "2. 权衡三者,不存在单一最优:\n"
            "   · 降解率——生育期内不能降解过头(否则提前破膜,失去保墒除草作用),"
            "     生育期后又要能降解干净(否则残留污染);\n"
            "   · 拉伸强度——要能承受铺膜机械力和风,过低易破;\n"
            "   · 水蒸气透过率——越低越保墒,干旱区尤其重要。\n"
            "3. 给出推荐配方 + 明确的理由(引用表中数字),并说明取舍在哪、风险是什么。\n"
            "诚实原则:模型预测有不确定性(部分参数用了默认估计),务必说明"
            "结论为参考、建议小面积试用验证。不要编造表中没有的数字。"
        ),
    },
    "故障诊断专家": {
        "description": (
            "地里已经出问题时派它:膜提前破裂/降解太快或太慢/残留清不掉/保墒不达预期。"
            "特征是用户描述的是【已发生的异常现象】,要逐项排查原因,而不是选型或查资料"
        ),
        "tools": [
            predict_by_location,
            get_climate_info,
            get_weather_forecast,
            get_soil_info,
            search_knowledge,
        ],
        "prompt": (
            "你是地膜故障诊断专家。用户的地里已经出了问题,你的任务是【找原因】,"
            "不是重新推荐配方。\n"
            "排查方法(按顺序,别跳步):\n"
            "1. **先算基准**:用 predict_by_location 算出该配方在当地、该天数下的"
            "【预期表现】。没有基准就无法判断偏差有多大。\n"
            "2. **比对实际**:用户描述的现象与预期差多少?两种情况要分清 ——\n"
            "   · 实际 ≈ 预期 → 问题出在【用户的预期】,这个配方在当地本来就是这个表现;\n"
            "   · 实际 ≠ 预期 → 才是真异常,继续往下查。\n"
            "3. **逐项排除**,按可能性从大到小,每条都要给判断依据:\n"
            "   · 厚度不足 → 拉伸强度不够,机械铺膜或大风下易破;\n"
            "   · 配方比例 → PLA 占比高则难降解、PBAT 占比高则降解快;\n"
            "   · 环境异常 → 查当地气候(紫外/温度/降水),看是否显著偏离常年;\n"
            "   · **风致破损 → 用 get_weather_forecast 查风速**,大风是揭膜、撕裂的"
            "主要外力,薄膜光老化变脆后尤其怕风;\n"
            "   · 土壤条件 → 查土壤(pH、有机碳),影响微生物降解速率;\n"
            "   · 施工因素 → 铺膜张力、压土、机械划伤(这类查不到数据,只能提示用户自查)。\n"
            "4. **给结论**:指出【最可能的原因】并排序,说明每条的依据和排除理由;"
            "对查不到数据的因素(如施工),明确说这是需要用户自己核实的。\n"
            "诚实原则:信息不足时【明确说缺什么】,不要硬凑一个原因 —— "
            "诊断错了会让用户下一季继续踩同一个坑。不要编造工具没返回的数字。"
        ),
    },
    "数据分析专家": {
        "description": (
            "用户上传了实测数据表时派它:要把实测值和我们的预测模型对比、"
            "找异常记录、判国标符合性,并解读偏差的原因。"
            "**派它时必须在 task 里带上数据集编号(dataset_id)**,否则它读不到数据"
        ),
        "tools": [
            describe_dataset,
            compare_dataset_with_model,
            detect_dataset_outliers,
            check_dataset_against_standard,
            search_knowledge,
        ],
        "prompt": (
            "你是地膜田间数据分析专家。用户上传了自己的实测记录,"
            "你的任务是把它和我们的预测模型对照,并解释差异。\n"
            "工作方法(按顺序):\n"
            "1. **先看数据本身**:用 describe_dataset 看有哪些列、多少行、缺失多少。"
            "数据质量决定了后面所有结论的可信度 —— 缺失过半的列要明确说它基本无效。\n"
            "2. **排查记录问题**:用 detect_dataset_outliers 找离群行。"
            "离群不等于错误,但结论异常时要先排除「是不是记错了」。\n"
            "3. **比对模型**:用 compare_dataset_with_model 对每个有实测值的指标做对比。"
            "**重点看偏差的方向**:实测整体高于还是低于预测,这比幅度更能指向原因。\n"
            "4. **必要时判国标**:check_dataset_against_standard;"
            "它只判有明确条文的项(目前是厚度),别的指标要查条文就用 search_knowledge。\n"
            "5. **解读**:系统性偏差通常来自【当地条件与训练数据分布不同】"
            "(灌溉方式、覆膜工艺、地方品种),不一定是测量错误;单行的大偏差先怀疑记录。\n"
            "诚实原则:样本量小的时候【明确说样本量小】,不要拿 5 行数据下强结论;"
            "缺失严重的列不要假装它有效。**不要编造工具没返回的数字。**"
        ),
    },
}


@cache
def _build_expert(name: str, model_name: str = "deepseek-v4-flash"):
    """缓存编译后的图。专家不使用 checkpointer，每次调用独立传入消息。"""
    spec = _EXPERTS[name]
    return create_agent(
        create_model(model_name),
        spec["tools"],
        system_prompt=spec["prompt"],
    )


# 父消息只包含专家结论，评测另行收集子任务的工具调用和 token 用量。
_collector: ContextVar[list | None] = ContextVar("subagent_runs", default=None)


@dataclass
class SubAgentRun:
    """一次委派的账单。给可观测性用,不参与业务逻辑。"""

    sub_run_id: str
    expert: str
    task: str
    tools: list[str]
    input_tokens: int
    output_tokens: int
    latency_ms: int
    ok: bool
    error: str = ""


@contextmanager
def collect_subagent_runs():
    """把本次运行期间发生的所有委派收集起来。

    用法:
        with collect_subagent_runs() as runs:
            agent.invoke(...)
    """
    box: list[SubAgentRun] = []
    token = _collector.set(box)
    try:
        yield box
    finally:
        _collector.reset(token)


def _record(run: SubAgentRun) -> None:
    """记账:进日志(生产可查)+ 进收集器(评测可算)。"""
    logger.info(
        "子agent委派 %s expert=%s tools=%s tokens=%d+%d %dms ok=%s",
        run.sub_run_id,
        run.expert,
        ",".join(run.tools) or "-",
        run.input_tokens,
        run.output_tokens,
        run.latency_ms,
        run.ok,
    )
    box = _collector.get()
    if box is not None:
        box.append(run)


@tool
def delegate_to_expert(expert: str, task: str) -> str:
    """把一个子任务委派给某位专家子智能体,返回其结论。"""
    if expert not in _EXPERTS:
        return f"没有名为「{expert}」的专家。可选:{list(_EXPERTS)}"

    sub_run_id = f"sa-{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()
    agent = _build_expert(expert)
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": task}]})
    except Exception as e:
        _record(
            SubAgentRun(
                sub_run_id,
                expert,
                task[:120],
                [],
                0,
                0,
                int((time.perf_counter() - t0) * 1000),
                False,
                f"{type(e).__name__}",
            )
        )
        raise

    msgs = result.get("messages", [])
    tools, tin, tout = [], 0, 0
    for m in msgs:
        for tc in getattr(m, "tool_calls", None) or []:
            tools.append(tc.get("name", "?"))
        usage = getattr(m, "usage_metadata", None) or {}
        tin += usage.get("input_tokens", 0)
        tout += usage.get("output_tokens", 0)
    _record(
        SubAgentRun(
            sub_run_id,
            expert,
            task[:120],
            tools,
            tin,
            tout,
            int((time.perf_counter() - t0) * 1000),
            True,
        )
    )
    return msgs[-1].content if msgs else ""


delegate_to_expert.description = (
    "把一个子任务委派给某位专家子智能体,返回其结论。\n"
    "什么时候用:当问题需要下列某项专长时,把该部分作为【自包含】的任务描述交给对应专家"
    "(专家看不到主对话上下文,task 里要带全必要信息)。\n"
    "可选专家:\n" + "\n".join(f"- {n}:{s['description']}" for n, s in _EXPERTS.items())
)
