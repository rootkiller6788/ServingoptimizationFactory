"""Pareto 前沿：支配、分层、超体积、间距、膝点。

⚠️ **所有目标都按「越大越好」的统一方向**（`schema.objectives_of` 里已经
把 P99 与显存取了负）。这里不再做任何方向转换 —— 方向转换只在一处发生，
否则迟早有一处忘了取负，而那会**静默地**把前沿算反：
产物里会出现一条「延迟越差越靠前」的曲线，而且它看起来很正常。

⚠️ **超体积的参考点是外部传入的，不是内部算的。** 它必须在
「所有搜索器」之间**共用同一个**参考点，否则「A 的超体积 > B 的超体积」
里混进了「A 的参考点更宽松」这个因素。参考点在 `pipeline` 里算一次。

⚠️ 3D 超体积用**切片法**（精确），不是蒙特卡洛：蒙特卡洛的误差会让
「搜索比随机好多少」这个结论带上一个正比于 `1/√N` 的噪声，
而那个噪声的量级和真实增益是同一个数量级 —— 那样的判据是**不可判**的。
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from .schema import Trial, objectives_of

#: 支配判定的容差。**不是**为了「容忍浮点误差」这么简单：
#: 两条策略的指标差在 1e-12 级别时，说「A 支配 B」在数值上是
#: 无意义的 —— 那个差异可能来自求和顺序。用容差把它们判为**互不支配**，
#: 于是两个都会留在前沿上（保守方向）。
EPS = 1e-12


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """`a` 是否支配 `b`（全部按最大化方向）。"""
    better = False
    for x, y in zip(a, b):
        if x < y - EPS:
            return False
        if x > y + EPS:
            better = True
    return better


def fast_non_dominated_sort(points: Sequence[Sequence[float]]) -> list[int]:
    """快速非支配排序。返回每个点的**层号**（0 = 前沿）。

    复杂度 O(n²·m)。本项目的 n 在数百量级，够用；
    真要上万点得上分治，但那时候瓶颈也不在这里了。
    """
    n = len(points)
    if n == 0:
        return []
    dominated_by: list[int] = [0] * n
    dominates_list: list[list[int]] = [[] for _ in range(n)]
    ranks = [0] * n

    for i in range(n):
        for j in range(i + 1, n):
            if dominates(points[i], points[j]):
                dominates_list[i].append(j)
                dominated_by[j] += 1
            elif dominates(points[j], points[i]):
                dominates_list[j].append(i)
                dominated_by[i] += 1

    frontier = [i for i in range(n) if dominated_by[i] == 0]
    rank = 0
    while frontier:
        nxt: list[int] = []
        for i in frontier:
            ranks[i] = rank
            for j in dominates_list[i]:
                dominated_by[j] -= 1
                if dominated_by[j] == 0:
                    nxt.append(j)
        frontier = nxt
        rank += 1
    return ranks


def crowding_distance(points: Sequence[Sequence[float]]) -> list[float]:
    """NSGA-II 拥挤度。边界点记 `inf`（它们必须保留）。"""
    n = len(points)
    if n == 0:
        return []
    if n <= 2:
        return [float("inf")] * n
    m = len(points[0])
    dist = [0.0] * n
    for axis in range(m):
        order = sorted(range(n), key=lambda i: (points[i][axis], i))
        lo = points[order[0]][axis]
        hi = points[order[-1]][axis]
        span = hi - lo
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        if span <= 0:
            continue
        for k in range(1, n - 1):
            i = order[k]
            if not math.isfinite(dist[i]):
                continue
            prev_v = points[order[k - 1]][axis]
            next_v = points[order[k + 1]][axis]
            dist[i] += (next_v - prev_v) / span
    return dist


# --------------------------------------------------------------------------
# 超体积
# --------------------------------------------------------------------------


def hypervolume_2d(points: Iterable[tuple[float, float]],
                   ref: tuple[float, float]) -> float:
    """2D 超体积（最大化，精确）。"""
    pts = sorted((p for p in points if p[0] > ref[0] and p[1] > ref[1]),
                 key=lambda p: (-p[0], -p[1]))
    hv = 0.0
    best_y = ref[1]
    for x, y in pts:
        if y > best_y:
            hv += (x - ref[0]) * (y - best_y)
            best_y = y
    return hv


def hypervolume_3d(points: Iterable[Sequence[float]],
                   ref: Sequence[float]) -> float:
    """3D 超体积，**切片法**（精确）。

    按 z 值切片；每一层内的点投影到 (x, y) 后是一个 2D 超体积问题。
    """
    pts = [tuple(p) for p in points
           if len(p) >= 3 and all(p[i] > ref[i] for i in range(3))]
    if not pts:
        return 0.0
    zs = sorted({p[2] for p in pts} | {float(ref[2])}, reverse=True)
    total = 0.0
    for i in range(len(zs) - 1):
        z_hi, z_lo = zs[i], zs[i + 1]
        dz = z_hi - z_lo
        if dz <= 0:
            continue
        layer = [(p[0], p[1]) for p in pts if p[2] >= z_hi - EPS]
        total += dz * hypervolume_2d(layer, (float(ref[0]), float(ref[1])))
    return total


def hypervolume(points: Sequence[Sequence[float]],
                ref: Sequence[float]) -> float:
    """按目标数分派。"""
    if not points:
        return 0.0
    m = len(points[0])
    if m == 1:
        return max(0.0, max(p[0] for p in points) - ref[0])
    if m == 2:
        return hypervolume_2d([(p[0], p[1]) for p in points],
                              (ref[0], ref[1]))
    return hypervolume_3d(points, ref)


def reference_point(points: Sequence[Sequence[float]],
                    slack: float = 0.05) -> list[float]:
    """参考点 = 各轴最小值再往外放 `slack`。

    ⚠️ 由**全部** trial 决定，所以它必须在所有搜索器之间共享。
    如果每个搜索器各自算参考点，「A 比 B 好」里就混进了
    「A 的参考点更宽松」—— 一个看不见的偏差。
    """
    if not points:
        return [0.0, 0.0, 0.0]
    m = len(points[0])
    ref: list[float] = []
    for axis in range(m):
        vals = [p[axis] for p in points]
        lo, hi = min(vals), max(vals)
        span = hi - lo if hi > lo else max(1e-9, abs(hi) * 1e-6)
        ref.append(lo - slack * span)
    return ref


def spacing(points: Sequence[Sequence[float]]) -> float:
    """前沿点的**间距**（越小越均匀）。少于 2 个点返回 0。

    ⚠️ 距离在**归一化空间**里算：三个目标的量纲完全不同
    （tokens/s 是几百，毫秒是几千），不归一化的话「间距」几乎只由
    量纲最大的那根轴决定。
    """
    pts = list(points)
    if len(pts) < 2:
        return 0.0
    m = len(pts[0])
    lo = [min(p[a] for p in pts) for a in range(m)]
    hi = [max(p[a] for p in pts) for a in range(m)]
    span = [(hi[a] - lo[a]) if hi[a] > lo[a] else 1.0 for a in range(m)]
    norm = [[(p[a] - lo[a]) / span[a] for a in range(m)] for p in pts]

    d: list[float] = []
    for i, p in enumerate(norm):
        best = float("inf")
        for j, q in enumerate(norm):
            if i == j:
                continue
            dist = math.sqrt(sum((p[a] - q[a]) ** 2 for a in range(m)))
            best = min(best, dist)
        d.append(best)
    if not d:
        return 0.0
    mean_d = sum(d) / len(d)
    return math.sqrt(sum((x - mean_d) ** 2 for x in d) / len(d))


def knee_index(points: Sequence[Sequence[float]]) -> int:
    """膝点：归一化后**离理想点最近**的那个。返回下标（空集返回 -1）。

    ⚠️ 这只是一种定义。膝点的定义有多种（最大曲率、最大边际收益…），
    换定义会换出不同的点 —— 所以报告里必须写明用的是哪一种，
    不能只写「推荐这个点」。
    """
    pts = list(points)
    if not pts:
        return -1
    if len(pts) == 1:
        return 0
    m = len(pts[0])
    lo = [min(p[a] for p in pts) for a in range(m)]
    hi = [max(p[a] for p in pts) for a in range(m)]
    span = [(hi[a] - lo[a]) if hi[a] > lo[a] else 1.0 for a in range(m)]
    best_i, best_d = 0, float("inf")
    for i, p in enumerate(pts):
        d = math.sqrt(sum(((hi[a] - p[a]) / span[a]) ** 2 for a in range(m)))
        if d < best_d:
            best_d, best_i = d, i
    return best_i


# --------------------------------------------------------------------------
# 对 `Trial` 的封装
# --------------------------------------------------------------------------


def annotate(trials: list[Trial], feasible_only: bool = True) -> list[Trial]:
    """给每个 trial 填 `rank` / `on_frontier` / `crowding`，**就地**改。

    ⚠️ 前沿只在**可行点**里算（`feasible_only=True`）。这是刻意的：
    一个「吞吐极高但 P99 超了 10 倍」的策略**不是**一个可选项，
    让它出现在前沿上等于给用户一个不能用的推荐。
    不可行点仍然保留在 `trials` 里（它们是「约束为什么 binding」的证据），
    只是 `rank` 在不可行集合内部算。
    """
    for t in trials:
        t.rank = -1
        t.on_frontier = False
        t.crowding = float("nan")

    pool = [t for t in trials if t.feasible] if feasible_only else list(trials)
    if not pool:
        return trials
    points = [objectives_of(t.metrics) for t in pool]
    ranks = fast_non_dominated_sort(points)
    crowd = crowding_distance(points)
    for t, r, c in zip(pool, ranks, crowd):
        t.rank = r
        t.on_frontier = (r == 0)
        t.crowding = c
    return trials


def frontier_of(trials: Iterable[Trial]) -> list[Trial]:
    """可行前沿上的点，按 `objectives_of` 排序（**顺序确定**）。

    ⚠️ 排序键里带 `sid`：两条策略的指标完全相同时（策略空间里的
    「平台」），顺序会落到 `list` 插入顺序上，而那取决于搜索器采样顺序 ——
    于是「前沿上第一个点」会在两次运行之间漂移，而它正是报告里的「推荐点」。
    """
    pts = [t for t in trials if t.on_frontier and t.feasible]
    pts.sort(key=lambda t: (-t.metrics.throughput_tps,
                            t.metrics.p99_e2e_ms,
                            t.metrics.vram_peak_mb,
                            t.strategy.sid))
    return pts


def frontier_summary(trials: Sequence[Trial], ref: Sequence[float]) -> dict[str, Any]:
    """前沿的汇总读数：点数、超体积、间距、膝点、各轴范围。"""
    pts = list(trials)
    if not pts:
        return {"n_points": 0, "hypervolume": 0.0, "spacing": 0.0,
                "knee_sid": "", "axis_range": {}}
    objs = [objectives_of(t.metrics) for t in pts]
    ki = knee_index(objs)
    return {
        "n_points": len(pts),
        "hypervolume": hypervolume(objs, ref),
        "spacing": spacing(objs),
        "knee_sid": pts[ki].strategy.sid if ki >= 0 else "",
        "axis_range": {
            "throughput_tps": [min(o[0] for o in objs), max(o[0] for o in objs)],
            "p99_e2e_ms": [min(-o[1] for o in objs), max(-o[1] for o in objs)],
            "vram_peak_mb": [min(-o[2] for o in objs), max(-o[2] for o in objs)],
        },
    }
