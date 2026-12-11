"""随机搜索：**基线**。

⚠️ 它的存在不是为了「赢」，是为了当**分母**。
验收标准里有一条「搜索优于随机」，没有这个基线那句话就无从验证。

⚠️ 它与另外两个搜索器共用**完全相同的初始化**（前 `init_points` 个点
由 `base.run_search` 用同一个 RNG 流派生，与搜索器无关），
所以三者的差异只来自 `init_points` 之后的提议策略。
这一点如果破坏了（比如让随机搜索自己多抽几个初始点），
「搜索更好」里就混进了「它起点更多」。
"""

from __future__ import annotations

from ..rng import Rng
from ..schema import Strategy
from ..strategy import random_strategy
from .base import SearchState


class RandomSearcher:
    name = "random"

    def propose(self, state: SearchState, rng: Rng, n: int) -> list[Strategy]:
        # 多提议 2 倍：外层会过滤重复，纯随机的重复率在预算末期不低
        return [random_strategy(rng) for _ in range(max(n, 2 * n))]
