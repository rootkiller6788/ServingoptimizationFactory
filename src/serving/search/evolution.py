"""进化搜索：非支配排序 + 拥挤度 + 锦标赛 + 变异。

⚠️ 这里的**分层与拥挤度是搜索内部的选择压力**，不参与最终判定。
最终前沿由 `pareto.annotate` 在全部 trial 上重算一遍 ——
搜索过程中的 rank 会随着新点加入而变，用历史 rank 去推荐点
等于用了过期信息（一个点在前 50 次评估里是前沿，加入第 51 个之后
可能已经被支配了）。

⚠️ 变异步长分布：70% 单维、30% 双维。双维变异是必要的 ——
策略空间里有**成对生效**的维度（`continuous` 与 `prefill_chunk`、
`spec_depth` 与 `draft_model`），只改一个会让大多数变异落到结构剪枝上，
进化实际上退化成「在一个受限子空间里游走」。
"""

from __future__ import annotations

from .. import pareto
from ..rng import Rng
from ..schema import Strategy
from ..strategy import mutate
from .base import SearchState, tournament

#: 单维变异的概率（其余为双维）
P_SINGLE_AXIS = 0.7


class EvolutionSearcher:
    name = "evolution"

    def propose(self, state: SearchState, rng: Rng, n: int) -> list[Strategy]:
        if not state.trials:
            raise ValueError("evolution: 初始化点为空")
        # 用**当前全部** trial 重算分层与拥挤度（历史 rank 已过期）
        pareto.annotate(state.trials)

        out: list[Strategy] = []
        target = max(n, 2 * n)          # 多提议一些，抵消重复
        guard = 0
        while len(out) < target and guard < 40 * target:
            guard += 1
            parent = tournament(state, rng, k=3)
            n_axes = 1 if rng.random() < P_SINGLE_AXIS else 2
            child = mutate(rng, parent.strategy, n_axes=n_axes)
            if child.sid != parent.strategy.sid:
                out.append(child)
        if not out:
            out = [mutate(rng, t.strategy, n_axes=2) for t in state.trials[:n]]
        return out
