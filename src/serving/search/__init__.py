"""搜索器注册表。

⚠️ 顺序**由配置决定**（`search.searchers`），不由这里的字典顺序决定。
配置里的列表顺序会直接决定报告里表格的行序 —— 而「随机基线排第一行」
和「排最后一行」会让同一份数据读起来不一样。
"""

from __future__ import annotations

from .base import SearchResult, SearchState, Searcher, run_search
from .bayesian import BayesianSearcher
from .evolution import EvolutionSearcher
from .random_search import RandomSearcher

#: 名字 → 类。新增搜索器只要在这里注册。
REGISTRY: dict[str, type] = {
    "random": RandomSearcher,
    "evolution": EvolutionSearcher,
    "bayesian": BayesianSearcher,
}

#: 基线搜索器的名字（验收标准里的「分母」）
BASELINE = "random"


def build(names: list[str]) -> list[Searcher]:
    out: list[Searcher] = []
    for name in names:
        if name not in REGISTRY:
            raise KeyError(
                f"未知搜索器 {name!r}；可选：{sorted(REGISTRY)}"
            )
        out.append(REGISTRY[name]())
    return out


__all__ = [
    "REGISTRY", "BASELINE", "SearchResult", "SearchState", "Searcher",
    "run_search", "build", "RandomSearcher", "EvolutionSearcher",
    "BayesianSearcher",
]
