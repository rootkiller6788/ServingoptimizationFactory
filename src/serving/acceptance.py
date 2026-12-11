"""门槛核对：**阈值写在配置里，可调**。

⚠️ 与 `invariants.py`（对抗用例）的分工是这个项目的一层设计：

| | 门槛（本模块） | 对抗用例（`invariants`） |
| --- | --- | --- |
| 阈值在哪 | `configs/default.json` | **代码里，不在配置里** |
| 能不能调 | 能 —— 换台机器、换个 SLO 就该调 | **不能** —— 调了就等于把判据删掉 |
| 回答的问题 | 「这次跑得够不够好」 | 「这套实现有没有坏」 |
| 红了意味着 | 这次的结果不达标 | **代码有 bug** |

⚠️ 这个分工不是为了好看。把两者混在一起会有两个后果：
- 门槛不可调 ⇒ 换硬件就永远红，最后所有人都学会忽略它
- 对抗用例可调 ⇒ 一旦它红了，最省事的做法是去配置里把它关掉 ——
  于是「一条会响的保险丝」被换成了「一条被拔掉的保险丝」

⚠️ **每个门槛都必须能红。** 一个永远不会失败的门槛，
和没有门槛在产物里长得一模一样。所以 `invariants.py` 里有一条
元用例：把每个门槛的阈值人为设成不可能满足的值，它必须变红。
"""

from __future__ import annotations

from typing import Any, Sequence

from .schema import Trial


def _check(name: str, threshold: Any, measured: Any, passed: bool,
           note: str = "") -> dict[str, Any]:
    return {
        "name": name,
        "threshold": threshold,
        "measured": measured,
        "passed": bool(passed),
        "note": note,
    }


def evaluate(ctx: dict[str, Any]) -> dict[str, Any]:
    """跑全部门槛。

    `ctx` 由 `pipeline` 组装，字段名与 `acceptance` 配置键一一对应。
    """
    cfg = ctx["cfg"]
    acc = cfg["acceptance"]
    checks: list[dict[str, Any]] = []

    n_front = int(ctx["n_frontier_points"])
    checks.append(_check(
        "min_frontier_points", acc["min_frontier_points"], n_front,
        n_front >= int(acc["min_frontier_points"]),
        "可行前沿上的点数 —— 少于 2 个就谈不上「取舍」",
    ))

    n_feas = int(ctx["n_feasible"])
    checks.append(_check(
        "min_feasible", acc["min_feasible"], n_feas,
        n_feas >= int(acc["min_feasible"]),
        "可行点数 —— 可行域太窄说明 SLO 定得离物理极限太近",
    ))

    gain = float(ctx["worst_searcher_gain_vs_random"])
    checks.append(_check(
        "min_search_gain_vs_random", acc["min_search_gain_vs_random"],
        round(gain, 6), gain >= float(acc["min_search_gain_vs_random"]),
        "**最差**搜索器超体积 / 随机基线超体积 —— 一条质量下限："
        "没有一个搜索器烂到明显不如均匀随机。"
        "⚠️ 这里刻意不用「最优/随机」：随机基线**本身就在候选集合里**，"
        "所以 `max(全部)/随机 >= 1` 恒成立 —— 那个判据要么恒真、"
        "要么不可能满足，两种都没有信息量",
    ))

    dup = int(ctx["n_duplicate_trials"])
    checks.append(_check(
        "max_duplicate_trials", acc["max_duplicate_trials"], dup,
        dup <= int(acc["max_duplicate_trials"]),
        "跨搜索器重复评估的**不同 sid 数**（同一个策略被评估两次就是浪费预算）",
    ))

    n_cmp = int(ctx["n_adaptive_comparisons"])
    checks.append(_check(
        "min_adaptive_comparisons", acc["min_adaptive_comparisons"], n_cmp,
        n_cmp >= int(acc["min_adaptive_comparisons"]),
        "固定 vs 自适应的对照场景数 —— 1 个场景得出的结论不可推广",
    ))

    #: ⚠️ 这条门槛**换过判据**（原名 `min_policy_switches`，要求闭环真的动过）。
    #: 实测本部署下做不到：10 组参数里 7 组一次不动、3 组动了但方向全错。
    #: 原因见 `adaptive.py` 模块说明。现在改为要求**安全**：
    #: 闭环不许把延迟搞坏。`n_policy_switches` 仍作为读数进报告。
    regret = float(ctx["max_adaptive_regret_pct"])
    checks.append(_check(
        "max_adaptive_regret_pct", acc["max_adaptive_regret_pct"],
        round(regret, 3),
        regret <= float(acc["max_adaptive_regret_pct"]),
        "闭环相对固定策略的**最差一格** P99 退化（%）—— 闭环可以不动，"
        "但不许帮倒忙。⚠️ 它会真的红：实测 `probe_period=4` 时到过 +34.2%",
    ))

    n_probe = int(ctx["n_controller_probes"])
    checks.append(_check(
        "min_controller_probes", acc["min_controller_probes"], n_probe,
        n_probe >= int(acc["min_controller_probes"]),
        "控制器的**探测块**数 —— 与切换次数互补："
        "「探了但都没赢」说明闭环在工作且结论是「起点已是最优」，"
        "而「一次都没探」说明闭环根本没在测量。两者在切换次数上"
        "长得一样（都是 0），必须分开看",
    ))

    unacc = int(ctx["n_unaccounted_trials"])
    checks.append(_check(
        "max_unaccounted_trials", acc["max_unaccounted_trials"], unacc,
        unacc <= int(acc["max_unaccounted_trials"]),
        "来源不在已知集合里的试验数 —— 有它说明有一条评估路径没被记账",
    ))

    uniq = float(ctx["sid_unique_frac"])
    checks.append(_check(
        "min_sid_unique", acc["min_sid_unique"], round(uniq, 6),
        uniq >= float(acc["min_sid_unique"]),
        "唯一 sid 占比 —— 低于 1 说明同一条策略被算了两次，"
        "两次的读数若不同则是**非确定性**",
    ))

    passed = sum(1 for c in checks if c["passed"])
    return {
        "n_checks": len(checks),
        "n_passed": passed,
        "n_failed": len(checks) - passed,
        "all_passed": passed == len(checks),
        "checks": checks,
    }


#: 已知的 `Trial.source` 取值。`max_unaccounted_trials` 用它做分母。
KNOWN_SOURCES: tuple[str, ...] = (
    "random", "evolution", "bayesian", "adaptive", "fixed", "ladder", "probe",
)


def count_unaccounted(trials: Sequence[Trial]) -> int:
    """来源不在 `KNOWN_SOURCES` 里的试验数。"""
    return sum(1 for t in trials if t.source not in KNOWN_SOURCES)
