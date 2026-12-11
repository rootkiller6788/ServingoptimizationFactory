"""搜索器骨架：协议、**去重**、预算记账、评估循环。

⚠️ **三个搜索器共用同一个评估函数、同一条请求流、同一个预算。**
少任何一条，「搜索器 A 比 B 好」这个结论就不可比：
- 不同请求流 → 差异里混进运气
- 不同预算 → 差异里混进「谁跑得久」
- 不同评估函数 → 差异里混进实现细节

⚠️ **去重是必需的，不是优化**。策略空间里有大量结构等价的组合
（比如 `decode_batch` 在 `batch_size` 已经更小时完全不起作用），
重复评估它们等于把预算花在同一个点上。去重按 `sid`，
并把「提议了多少次重复」记下来 —— 那个比例本身是**空间冗余度**的读数。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from ..rng import Rng
from ..schema import Strategy, Trial, objectives_of
from ..strategy import random_strategy

EvaluateFn = Callable[[Strategy], Trial]


@dataclass
class SearchState:
    """搜索过程中的全部状态。搜索器只看它，不碰外部。"""

    budget: int
    init_points: int
    trials: list[Trial] = field(default_factory=list)
    seen: dict[str, Trial] = field(default_factory=dict)
    n_proposed: int = 0
    n_duplicates: int = 0

    @property
    def n_evaluated(self) -> int:
        return len(self.trials)

    @property
    def points(self) -> list[tuple[float, float, float]]:
        return [objectives_of(t.metrics) for t in self.trials]

    @property
    def strategies(self) -> list[Strategy]:
        return [t.strategy for t in self.trials]

    def has(self, s: Strategy) -> bool:
        return s.sid in self.seen

    def add(self, t: Trial) -> None:
        self.trials.append(t)
        self.seen[t.strategy.sid] = t

    def best_by_throughput(self) -> Trial | None:
        feas = [t for t in self.trials if t.feasible]
        if not feas:
            return None
        return max(feas, key=lambda t: (t.metrics.throughput_tps,
                                        -t.metrics.p99_e2e_ms,
                                        t.strategy.sid))


class Searcher(Protocol):
    """搜索器协议。`propose` 返回**待评估的候选**（可以包含重复，外层会过滤）。"""

    name: str

    def propose(self, state: SearchState, rng: Rng, n: int) -> list[Strategy]: ...


@dataclass
class SearchResult:
    """一个搜索器的完整结果。"""

    searcher: str
    trials: list[Trial]
    budget: int
    n_proposed: int
    n_duplicates: int
    proposal_log: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n_evaluated(self) -> int:
        return len(self.trials)

    def to_dict(self) -> dict[str, Any]:
        return {
            "searcher": self.searcher,
            "budget": self.budget,
            "n_proposed": self.n_proposed,
            "n_evaluated": self.n_evaluated,
            "n_duplicates": self.n_duplicates,
            "duplicate_frac": (self.n_duplicates / self.n_proposed
                               if self.n_proposed else 0.0),
        }


def run_search(searcher: Searcher, cfg: dict[str, Any],
               evaluate_fn: EvaluateFn) -> SearchResult:
    """跑一个搜索器，直到用完预算。

    ⚠️ 预算按**评估次数**算，不是按提议次数。提议重复的策略不消耗预算，
    但也不贡献信息 —— 如果某个搜索器大量提议重复，它会「跑得更久」
    却拿到同样多的信息。所以 `n_duplicates` 必须记下来并进报告。
    """
    budget = int(cfg["search"]["budget"])
    init = int(cfg["search"]["init_points"])
    offset = int(cfg["search"].get("seed_offset", {}).get(searcher.name, 0))
    rng = Rng("search", searcher.name, cfg["seed"], offset)

    state = SearchState(budget=budget, init_points=init)
    log: list[dict[str, Any]] = []
    stall = 0

    while state.n_evaluated < budget:
        need = budget - state.n_evaluated
        if state.n_evaluated < init:
            # 初始化：均匀随机铺开（所有搜索器共用同一策略，保证公平）
            cands = [random_strategy(rng) for _ in range(need)]
        else:
            cands = searcher.propose(state, rng, need)

        progressed = False
        for s in cands:
            state.n_proposed += 1
            if state.has(s):
                state.n_duplicates += 1
                continue
            trial = evaluate_fn(s)
            state.add(trial)
            log.append({
                "n": state.n_evaluated,
                "sid": s.sid,
                "throughput_tps": trial.metrics.throughput_tps,
                "p99_e2e_ms": trial.metrics.p99_e2e_ms,
                "vram_peak_mb": trial.metrics.vram_peak_mb,
                "feasible": trial.feasible,
            })
            progressed = True
            if state.n_evaluated >= budget:
                break

        if not progressed:
            # 搜索器提议的全是重复：补一批随机，避免死循环。
            # ⚠️ 这不是「兜底」而是**必需**：策略空间有限（约 17 万），
            # 而预算可能接近它的一个可观比例，末期必然大量撞重。
            stall += 1
            if stall > 32:
                break
            for _ in range(min(8, budget - state.n_evaluated)):
                s = random_strategy(rng)
                state.n_proposed += 1
                if state.has(s):
                    state.n_duplicates += 1
                    continue
                trial = evaluate_fn(s)
                state.add(trial)
                log.append({
                    "n": state.n_evaluated, "sid": s.sid,
                    "throughput_tps": trial.metrics.throughput_tps,
                    "p99_e2e_ms": trial.metrics.p99_e2e_ms,
                    "vram_peak_mb": trial.metrics.vram_peak_mb,
                    "feasible": trial.feasible,
                })
        else:
            stall = 0

    return SearchResult(searcher=searcher.name, trials=state.trials,
                        budget=budget, n_proposed=state.n_proposed,
                        n_duplicates=state.n_duplicates,
                        proposal_log=log)


def tournament(state: SearchState, rng: Rng, k: int = 3) -> Trial:
    """锦标赛选择（进化搜索用）。**顺序确定**：并列时按 sid。"""
    pool = state.trials
    if not pool:
        raise ValueError("tournament: 空种群")
    picks = [pool[int(rng.random() * len(pool)) % len(pool)] for _ in range(k)]
    picks.sort(key=lambda t: (t.rank if t.rank >= 0 else 10 ** 6,
                              -(t.crowding if t.crowding == t.crowding else 0.0),
                              t.strategy.sid))
    return picks[0]
