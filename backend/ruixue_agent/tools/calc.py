"""按厚度和覆膜面积估算用量，系数出处见 docs/数据来源.md。"""

from langchain_core.tools import tool

COVERAGE_COEFFICIENT: dict[str, float] = {
    "PE": 900.0,  # 普通聚乙烯地膜
    "生物降解": 1000.0,  # 全生物降解地膜(PBAT/PLA 等共混)
}

DEFAULT_THICKNESS_MM = 0.010  # 国标最小标称厚度,经济型常用值


def _normalize_film_type(raw: str) -> str | None:
    """先检查 PE 和不可降解的别名，避免把“不可降解”误判为生物降解。"""
    s = (raw or "").strip().upper()
    if s in COVERAGE_COEFFICIENT:
        return s
    if any(k in s for k in ("PE", "聚乙烯", "不可降解", "非降解", "普通")):
        return "PE"
    if any(k in s for k in ("降解", "PBAT", "PLA")):
        return "生物降解"
    return None


@tool
def estimate_film_usage(
    area_mu: float, film_type: str = "PE", thickness_mm: float = DEFAULT_THICKNESS_MM
) -> str:
    """估算指定面积、类型、厚度的地膜用量(kg)。

    参数:
        area_mu: 覆膜面积,单位亩。
        film_type: 地膜类型,"PE"(普通聚乙烯) 或 "生物降解"(全生物降解),默认 PE。
                   也接受"全生物降解""PBAT"等常见说法。
        thickness_mm: 地膜厚度,单位毫米,默认 0.010(国标最小标称厚度)。
    返回:
        一段说明用量的中文文字,含面积、类型、厚度、总用量。
    """
    kind = _normalize_film_type(film_type)
    if kind is None:
        raise ValueError(f"暂不支持的地膜类型「{film_type}」,可用:PE / 生物降解")
    if area_mu <= 0.0 or thickness_mm <= 0.0:
        raise ValueError("请输入正确的地膜面积和厚度")
    film_type = kind
    film_usage = COVERAGE_COEFFICIENT[film_type] * thickness_mm * area_mu
    return (
        f"面积为{area_mu}亩的种植区域下，{thickness_mm}毫米的{film_type}地膜，"
        f"总用量需要{film_usage:.1f}公斤"
    )


if __name__ == "__main__":
    print(estimate_film_usage.invoke({"area_mu": 10, "film_type": "PE"}))
    print(estimate_film_usage.invoke({"area_mu": 10, "film_type": "pe"}))
