"""可行性判定与**约束阶梯**。

⚠️ 这是「硬约束」形态的核心。README 的验收标准写得很死：

> 在 `P99 < T` 与 `VRAM < M` 约束下搜索出吞吐最优策略

所以 `P99` 与 `VRAM` 在这里是**约束**，不是目标轴上的两个自由维度。
但它们**同时**又是目标轴（见 `schema.objectives_of`）——
这不是矛盾，是刻意的：

- **约束**决定「哪些点有资格参与前沿」（可行域）
- **目标**决定「前沿长什么形状」（可行点之间的取舍）

如果只当约束（单目标优化吞吐），前沿会退化成一个点，
README 里那句「只优化吞吐会让延迟爆炸，只压延迟会让 GPU 空转」
就无从体现。

⚠️ **约束必须真的 binding**。一个永远不会被触发的约束，
和没有约束在产物里长得一模一样（`SOUL.md` 的第一条）。
所以：
1. `ladder` 沿两条轴各放松若干档，看**可行点数与最优吞吐是否真的在变**
2. `invariants.py` 里有一条对抗用例专门断言这个变化存在
3. 如果阶梯是平的，那说明约束没绑住 —— 那是**要写进报告的发现**，
   不是可以忽略的噪声
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from . import pareto
from .schema import Metrics, Trial, objectives_of

#: 违约原因的名字（报告与对抗用例共用）
VIOLATION_NAMES: tuple[str, ...] = (
    "p99_over",       # P99 超过上限
    "vram_over",      # 显存峰值超过上限
    "no_completion",  # 一个请求都没完成 —— 吞吐 0 是虚假读数
    "rejected_heavy",  # 超时丢弃比例过高
)

#: 被拒绝请求比例的容忍上限
MAX_REJECTED_FRAC = 0.10


def evaluate(m: Metrics, cfg: dict[str, Any],
             p99_max: float | None = None,
             vram_max: float | None = None) -> tuple[bool, tuple[str, ...]]:
    """判定可行性。返回 `(可行?, 违约原因元组)`。

    `p99_max` / `vram_max` 允许覆盖（阶梯用）。默认取配置里的值。
    """
    slo = cfg["slo"]
    p99_limit = float(slo["p99_e2e_ms_max"] if p99_max is None else p99_max)
    vram_limit = float(slo["vram_mb_max"] if vram_max is None else vram_max)

    bad: list[str] = []
    if not (m.p99_e2e_ms <= p99_limit):
        bad.append("p99_over")
    if not (m.vram_peak_mb <= vram_limit):
        bad.append("vram_over")

    total = m.n_done + m.n_rejected
    if m.n_done <= 0:
        bad.append("no_completion")
    elif total > 0 and (m.n_rejected / total) > MAX_REJECTED_FRAC:
        bad.append("rejected_heavy")
    return (not bad), tuple(bad)


def make_trial(tid: str, strategy: Any, metrics: Metrics,
               cfg: dict[str, Any], source: str) -> Trial:
    """把 `(策略, 指标)` 打包成 `Trial` 并判可行性。"""
    ok, violations = evaluate(metrics, cfg)
    return Trial(tid=tid, strategy=strategy, metrics=metrics, feasible=ok,
                 violations=violations, source=source)


# --------------------------------------------------------------------------
# 约束阶梯
# --------------------------------------------------------------------------


def _reassess(trials: Sequence[Trial], cfg: dict[str, Any],
              p99_max: float, vram_max: float) -> dict[str, Any]:
    """在给定阈值下重新判定可行性并算前沿读数。

    ⚠️ 只**重判**，不重跑模拟 —— 读数已经在 `trials` 里了。
    重跑会引入「同一个策略在两次评估里给出不同读数」的可能，
    而那样阶梯的变化里就混进了噪声。
    """
    feas: list[Trial] = []
    for t in trials:
        ok, bad = evaluate(t.metrics, cfg, p99_max, vram_max)
        if ok:
            feas.append(t)
    if not feas:
        # ⚠️ `nan` 不是合法 JSON。这一档没有可行点时，最优 P99 记成 `null`
        # （显式缺失），而不是让 `nan` 流进产物把 `emit.write_json` 炸掉。
        return {
            "n_feasible": 0, "best_throughput_tps": 0.0, "best_sid": "",
            "n_frontier": 0, "best_p99_ms": None,
        }
    objs = [objectives_of(t.metrics) for t in feas]
    ranks = pareto.fast_non_dominated_sort(objs)
    n_front = sum(1 for r in ranks if r == 0)
    best = max(feas, key=lambda t: (t.metrics.throughput_tps,
                                    -t.metrics.p99_e2e_ms,
                                    t.strategy.sid))
    return {
        "n_feasible": len(feas),
        "best_throughput_tps": best.metrics.throughput_tps,
        "best_sid": best.strategy.sid,
        "n_frontier": n_front,
        "best_p99_ms": best.metrics.p99_e2e_ms,
    }


def ladder(trials: Sequence[Trial], cfg: dict[str, Any]) -> dict[str, Any]:
    """沿 `P99` 与 `VRAM` 两条轴各放松若干档，记录可行域与最优吞吐的变化。

    ⚠️ 这里的**单调性**是一条可断言的性质：放松约束不可能让可行集变小，
    所以「可行点数」沿阶梯必须单调不减，「最优吞吐」也必须单调不减
    （可行集变大 ⇒ 取 max 的范围变大）。`invariants.py` 盯着它。
    如果哪一档反了，说明 `_reassess` 的实现有问题（比如阈值传反了）。
    """
    base_p99 = float(cfg["slo"]["p99_e2e_ms_max"])
    base_vram = float(cfg["slo"]["vram_mb_max"])

    lat_rows: list[dict[str, Any]] = []
    for f in cfg["ladder"]["latency_factors"]:
        limit = base_p99 * float(f)
        row = {"factor": float(f), "p99_max_ms": limit,
               "vram_max_mb": base_vram}
        row.update(_reassess(trials, cfg, limit, base_vram))
        lat_rows.append(row)

    vram_rows: list[dict[str, Any]] = []
    for f in cfg["ladder"]["vram_factors"]:
        limit = base_vram * float(f)
        row = {"factor": float(f), "p99_max_ms": base_p99,
               "vram_max_mb": limit}
        row.update(_reassess(trials, cfg, base_p99, limit))
        vram_rows.append(row)

    return {
        "base": {"p99_max_ms": base_p99, "vram_max_mb": base_vram},
        "latency_axis": lat_rows,
        "vram_axis": vram_rows,
        "latency_binding": _is_binding([r["n_feasible"] for r in lat_rows]),
        "vram_binding": _is_binding([r["n_feasible"] for r in vram_rows]),
    }


def _is_binding(n_feasible: list[int]) -> bool:
    """约束是否真的绑住了：放松它以后可行集**变大**了。

    ⚠️ 判据是「变大」，不是「不为零」。一个可行点很多的约束
    也可能完全没绑住（放松它一个点都不多）。
    """
    if len(n_feasible) < 2:
        return False
    return n_feasible[-1] > n_feasible[0]


def violation_histogram(trials: Sequence[Trial]) -> dict[str, int]:
    """违约原因直方图 —— 报告里「被挡掉多少、为什么」的来源。"""
    hist: dict[str, int] = {name: 0 for name in VIOLATION_NAMES}
    for t in trials:
        for v in t.violations:
            hist[v] = hist.get(v, 0) + 1
    return hist


def feasibility_summary(trials: Sequence[Trial]) -> dict[str, Any]:
    n = len(trials)
    feas = sum(1 for t in trials if t.feasible)
    return {
        "n_trials": n,
        "n_feasible": feas,
        "n_infeasible": n - feas,
        "feasible_frac": feas / n if n else 0.0,
        "violations": violation_histogram(trials),
    }


def best_feasible(trials: Sequence[Trial]) -> Trial | None:
    """可行点里吞吐最高的（**顺序确定**：吞吐 → P99 → sid）。"""
    feas = [t for t in trials if t.feasible]
    if not feas:
        return None
    return max(feas, key=lambda t: (t.metrics.throughput_tps,
                                    -t.metrics.p99_e2e_ms,
                                    t.strategy.sid))


def compare_scenarios(cfg: dict[str, Any],
                      runner: Callable[[dict[str, Any]], dict[str, Any]],
                      variants: Sequence[tuple[str, dict[str, Any]]]
                      ) -> list[dict[str, Any]]:
    """在若干场景（不同硬件 / 负载 / SLO）下各跑一遍，返回对照表。

    ⚠️ `runner` 是注入的：本模块不认识 pipeline。这样 `constraints`
    保持「只算约束」的单一职责，而 `pipeline` 决定怎么跑。
    """
    rows: list[dict[str, Any]] = []
    for name, override in variants:
        merged = dict(cfg)
        for key, value in override.items():
            merged[key] = value
        out = runner(merged)
        rows.append({"scenario": name, **out})
    return rows
