"""标量化：把多目标压成单目标，**只给搜索器内部选点用**。

⚠️ 这个模块的东西**不许出现在判定路径上**。前沿、可行性、推荐点
全部由 `pareto.py` 从**真实目标值**算出来；`objective.py` 的作用是
「在搜索过程中给候选点排个优先级」，仅此而已。

理由：一旦用标量化分数去判定「谁在前沿上」，
前沿的形状就会被权重**塑造**出来 —— 换一组权重会换出一条不同的前沿，
而那条前沿看起来同样合理。用户没法从产物里发现这件事。

⚠️ 权重均匀铺开（`weight_vectors`）也是刻意的：搜索器需要
**覆盖整条前沿**，不是只找某一个折中点。如果权重集中，
搜索会塌到一个区域，前沿点数上不去 —— 而那正是验收标准要考的东西。
"""

from __future__ import annotations

import math
from typing import Sequence


def ideal_point(points: Sequence[Sequence[float]]) -> list[float]:
    """各轴最优值（最大化方向）。空集返回空表。"""
    if not points:
        return []
    m = len(points[0])
    return [max(p[a] for p in points) for a in range(m)]


def nadir_point(points: Sequence[Sequence[float]]) -> list[float]:
    """各轴最差值（最大化方向）。"""
    if not points:
        return []
    m = len(points[0])
    return [min(p[a] for p in points) for a in range(m)]


def normalize(points: Sequence[Sequence[float]],
              lo: Sequence[float] | None = None,
              hi: Sequence[float] | None = None
              ) -> tuple[list[list[float]], list[float], list[float]]:
    """按轴归一到 `[0, 1]`。返回 `(归一化点, lo, hi)`。

    ⚠️ 轴范围为零（所有点在该轴上相同）时，分母取 1 而不是 0 ——
    否则整列变 `nan`，而 `nan` 参与比较时**永远返回 False**，
    于是支配判定会把所有点判成互不支配，前沿直接退化成全集。
    这是那种「产物看起来正常（点更多了！）但其实全错」的故障。
    """
    pts = list(points)
    if not pts:
        return [], list(lo or []), list(hi or [])
    m = len(pts[0])
    lo_l = list(lo) if lo is not None else [min(p[a] for p in pts) for a in range(m)]
    hi_l = list(hi) if hi is not None else [max(p[a] for p in pts) for a in range(m)]
    span = [(hi_l[a] - lo_l[a]) if hi_l[a] > lo_l[a] else 1.0 for a in range(m)]
    out = [[(p[a] - lo_l[a]) / span[a] for a in range(m)] for p in pts]
    return out, lo_l, hi_l


def tchebycheff(point: Sequence[float], weights: Sequence[float],
                ideal: Sequence[float], rho: float = 0.05) -> float:
    """增广加权 Tchebycheff 距离（**越小越好**）。

    `g(x) = max_i(w_i·|ideal_i - x_i|) + ρ·Σ_i w_i·|ideal_i - x_i|`

    ⚠️ 第二项（增广项）不是装饰：纯 Tchebycheff 在**非凸**前沿上
    会漏掉一部分点（经典的弱支配问题），增广项把它补回来。
    本项目的策略空间离散且大概率非凸，所以这个补丁是必需的。
    """
    if not point:
        return float("inf")
    m = len(point)
    worst = 0.0
    acc = 0.0
    for a in range(m):
        d = abs(ideal[a] - point[a]) * weights[a]
        acc += d
        if d > worst:
            worst = d
    return worst + rho * acc


def weight_vectors(n: int, m: int) -> list[list[float]]:
    """`m` 个目标上的 `n` 组**均匀**权重（和恒为 1，顺序确定）。

    m=3 时用单纯形格点；其它 m 用确定性序列。
    返回的顺序固定，保证搜索器两次运行探索方向一致。
    """
    if n <= 0 or m <= 0:
        return []
    if m == 1:
        return [[1.0]] * n
    if m == 2:
        return [[i / (n - 1), 1.0 - i / (n - 1)] for i in range(n)] if n > 1 \
            else [[0.5, 0.5]]
    if m == 3:
        # 单纯形格点：w1 + w2 + w3 = 1，步长 1/(k-1)
        k = max(2, int(math.ceil((3 * n) ** 0.5)))
        out: list[list[float]] = []
        for i in range(k + 1):
            for j in range(k + 1 - i):
                l = k - i - j
                out.append([i / k, j / k, l / k])
        out.sort(key=lambda w: (-w[0], -w[1], -w[2]))
        if len(out) >= n:
            step = len(out) / n
            return [out[min(len(out) - 1, int(i * step))] for i in range(n)]
        return out
    # 一般 m：确定性 Halton 式序列，再归一化
    out = []
    for i in range(n):
        raw = [((i + 1) * (a + 1)) % (n + 1) + 1 for a in range(m)]
        s = sum(raw)
        out.append([x / s for x in raw])
    return out


def scalarize_all(points: Sequence[Sequence[float]], weights: Sequence[float],
                  ideal: Sequence[float]) -> list[float]:
    """一组点在给定权重下的标量化分数（越小越好）。"""
    return [tchebycheff(p, weights, ideal) for p in points]


def diversity_gain(points: Sequence[Sequence[float]],
                   candidate: Sequence[float],
                   k: int = 5) -> float:
    """候选点到已有 `k` 个最近点的平均归一化距离。

    用于「前沿还很稀疏的地方优先探索」这个启发式。
    ⚠️ 它**不是**采集函数，只是进化搜索里用来维持多样性的一个辅助项；
    把它当成采集函数会让搜索退化成「哪里空去哪里」，
    完全不看目标值（`invariants` 里有一条用例盯着这个退化）。
    """
    pts = list(points)
    if not pts:
        return float("inf")
    m = len(candidate)
    lo = [min(p[a] for p in pts) for a in range(m)]
    hi = [max(p[a] for p in pts) for a in range(m)]
    span = [(hi[a] - lo[a]) if hi[a] > lo[a] else 1.0 for a in range(m)]
    ds = sorted(
        math.sqrt(sum(((candidate[a] - p[a]) / span[a]) ** 2 for a in range(m)))
        for p in pts
    )
    kk = min(k, len(ds))
    return sum(ds[:kk]) / kk
