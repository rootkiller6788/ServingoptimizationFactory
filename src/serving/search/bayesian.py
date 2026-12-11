"""贝叶斯式搜索：**RBF 代理 + UCB 采集**。

⚠️ 这是一个**简化代理**，不是完整的 GP：
- 不做矩阵求逆（省掉 Cholesky 与数值稳定性问题）
- 「不确定度」用**到最近已评估点的距离**近似，不是后验方差

这个简化必须写进报告。它带来的偏差是：代理在**已评估点稀疏**
的区域高估不确定度（和真 GP 一致），但在**点密集但目标值波动大**
的区域会低估不确定度（真 GP 会从邻居的分歧里读出「这里很乱」）。
所以本搜索器在**目标函数有强噪声**的问题上会不如真 GP ——
本项目的模拟是**确定**的（同一策略永远给同一读数），
这个偏差因此不显著。**换了有噪声的评估函数，这个结论就不成立。**

⚠️ 类别型维度用序号编码（`strategy.to_vector`），于是
「`fifo` 与 `sjf` 的距离」和「`fifo` 与 `class` 的距离」被算成 1 和 3 ——
这是**编码引入的虚假几何**。RBF 核会把它当真。缓解办法是候选池里
留出足够比例的纯随机点（`PURE_RANDOM_FRAC`），让真实空间结构
有机会自己浮现，而不是完全被编码几何支配。
"""

from __future__ import annotations

import math

from .. import objective
from ..rng import Rng
from ..schema import Strategy, objectives_of
from ..strategy import neighbors, random_strategy, to_vector
from .base import SearchState

#: 候选池里纯随机点的比例（其余为已评估点的邻居）
PURE_RANDOM_FRAC = 0.55

#: 候选池大小（相对单次提议量）
POOL_MULT = 24

#: UCB 的探索系数：随评估数衰减（先探索后利用）
KAPPA_START = 0.55
KAPPA_END = 0.08

#: RBF 核宽度的兜底（向量在 [0,1]^d 上）
SIGMA_FLOOR = 0.08


def _pairwise_sigma(X: list[list[float]]) -> float:
    """核宽度 = 各点到最近邻距离的中位数。

    ⚠️ 用中位数而不是均值：均值会被**离群点**（比如某个维度取了极值）
    拉大，于是核变得过平，代理退化成「全局平均」——
    一个永远给出同样预测的代理，其采集函数就只剩探索项，
    搜索退化成纯随机（而它看起来仍在「跑贝叶斯」）。
    """
    if len(X) < 2:
        return 0.5
    nn: list[float] = []
    for i, x in enumerate(X):
        best = float("inf")
        for j, y in enumerate(X):
            if i == j:
                continue
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, y)))
            if d < best:
                best = d
        nn.append(best)
    nn.sort()
    med = nn[len(nn) // 2]
    return max(SIGMA_FLOOR, med)


def _predict(X: list[list[float]], Y: list[tuple[float, ...]],
             x: list[float], sigma: float) -> tuple[list[float], float]:
    """RBF 加权预测 + 不确定度（到最近已评估点的距离）。"""
    if not X:
        return [0.0] * len(Y[0]) if Y else [0.0, 0.0, 0.0], 1.0
    two_s2 = 2.0 * sigma * sigma
    ws: list[float] = []
    nearest = float("inf")
    for xi in X:
        d2 = sum((a - b) ** 2 for a, b in zip(xi, x))
        ws.append(math.exp(-d2 / two_s2))
        d = math.sqrt(d2)
        if d < nearest:
            nearest = d
    sw = sum(ws)
    m = len(Y[0])
    if sw < 1e-12:
        return [0.0] * m, nearest
    pred = [sum(w * y[a] for w, y in zip(ws, Y)) / sw for a in range(m)]
    return pred, nearest


class BayesianSearcher:
    name = "bayesian"

    def propose(self, state: SearchState, rng: Rng, n: int) -> list[Strategy]:
        if not state.trials:
            raise ValueError("bayesian: 初始化点为空")

        X = [to_vector(t.strategy) for t in state.trials]
        Y = [objectives_of(t.metrics) for t in state.trials]
        sigma = _pairwise_sigma(X)
        ideal = objective.ideal_point(Y)
        weights = objective.weight_vectors(max(3, n // 2), len(Y[0]))

        # ---- 候选池 --------------------------------------------------
        pool_size = max(n, POOL_MULT * n)
        n_random = int(pool_size * PURE_RANDOM_FRAC)
        pool: list[Strategy] = [random_strategy(rng) for _ in range(n_random)]
        # 邻居：从当前较好的点周围挖（用吞吐排序取前 1/3 作种子）
        seeds = sorted(state.trials,
                       key=lambda t: (-t.metrics.throughput_tps,
                                      t.metrics.p99_e2e_ms,
                                      t.strategy.sid))
        seeds = seeds[:max(1, len(seeds) // 3)]
        guard = 0
        while len(pool) < pool_size and guard < 8 * pool_size:
            guard += 1
            s = seeds[int(rng.random() * len(seeds)) % len(seeds)]
            nb = neighbors(s.strategy)
            if not nb:
                pool.append(random_strategy(rng))
                continue
            pool.append(nb[int(rng.random() * len(nb)) % len(nb)])

        # ---- UCB 打分 -------------------------------------------------
        progress = min(1.0, state.n_evaluated / max(1, state.budget))
        kappa = KAPPA_START + (KAPPA_END - KAPPA_START) * progress
        unc_ref = max(1e-9, sigma)

        scored: list[tuple[float, str, Strategy]] = []
        for w_idx, cand in enumerate(pool):
            x = to_vector(cand)
            pred, unc = _predict(X, Y, x, sigma)
            # 多组权重轮转：每组权重对应前沿上的一个方向，
            # 保证搜索会沿整条前沿铺开，而不是塌到单一折中点
            w = weights[w_idx % len(weights)]
            exploit = -objective.tchebycheff(pred, w, ideal)
            explore = kappa * (unc / unc_ref)
            scored.append((exploit + explore, cand.sid, cand))

        # 顺序确定：分数降序，并列按 sid
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [s for _score, _sid, s in scored[:max(n, 2 * n)]]
