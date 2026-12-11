"""设计期望 vs 实测：**附录 B 的数据源**。

⚠️ 这个模块存在的理由，是 `SOUL.md` 里的第二条：

> 报告里的谎话比缺一句话危险得多，因为读者没法从报告内部发现它。

一份只写「跑通了、前沿有 12 个点」的报告，读起来和一份
「三条设计期望被推翻」的报告一样顺 —— 但后者的信息量高一个量级。
所以这里把**开工前的设计期望逐条写下来**，然后让代码去判定它们。

⚠️ 判据必须是**三值**的：`holds` / `falsified` / `inconclusive`。
只有两值（对/错）时，一个「样本不够、无法判定」的情况会被迫
二选一 —— 而两种选择都是在制造结论。`inconclusive` 不是失败的委婉说法，
它是一个诚实的读数：**「这个期望在当前工作点上测不出来」**。

⚠️ 每条期望都必须记录**它是怎么被测的**（`how`），否则
「holds」这个词没有内容 —— 读者无法判断它是被证明了还是被绕过去了。
"""

from __future__ import annotations

import math
from typing import Any, Callable

from . import model as M
from . import pareto, simulate, metrics as metrics_mod
from .schema import objectives_of

HOLDS = "holds"
FALSIFIED = "falsified"
INCONCLUSIVE = "inconclusive"


def _row(eid: str, title: str, expectation: str, how: str, verdict: str,
         detail: str, measured: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": eid, "title": title, "expectation": expectation, "how": how,
        "verdict": verdict, "detail": detail, "measured": measured or {},
    }


def _at_best_throughput(trials: list[Any], pred: Callable[[Any], bool]) -> Any:
    """在满足 `pred` 的**可行**试验里取「吞吐最高的那个点」。

    同吞吐时取 P99 最低的，再同则按 sid 定序（保证确定性）。

    ⚠️ **这个口径必须写清楚，因为它不是「最低 P99」。**

    曾经 E2 / E3 的声明写的是「各自的最低 P99」，而这里选的是
    「最高吞吐点」—— 判据与声明**指的不是同一个对象**。
    两个口径会给出**相反的结论**，以分块 prefill（E3）为例：

    - 「**最高吞吐点**的 P99」：整块略好（控制在了同一个工作点上）；
    - 「**最低 P99**」：分块好得多 —— 但那是**牺牲吞吐换来的**。

    两个都是真读数，回答的是不同问题。只报一个，等于让
    「分块到底好不好」变成由**指标选择**决定的结论 ——
    那不是一条读数，那是一个选择。所以现在两个都报。

    另外注意「跨组比最小值」有一个**样本量混淆**：两组可行点数不等时，
    点多的那组天然更容易取到更小的最小值。同吞吐点比较不受这个影响，
    所以它作为主判据，最小值作为补充读数。
    """
    pool = [t for t in trials if t.feasible and pred(t)]
    if not pool:
        return None
    return max(pool, key=lambda t: (t.metrics.throughput_tps,
                                    -t.metrics.p99_e2e_ms,
                                    t.strategy.sid))


def _min_p99(trials: list[Any], pred: Callable[[Any], bool]) -> float | None:
    """满足 `pred` 的**可行**试验里的最低 P99（没有可行点则 `None`）。

    这是「**牺牲吞吐能换到多低的尾巴**」这个问题的读数。
    与 `_at_best_throughput` 是**两个不同的口径**，不要互相替代。
    """
    pool = [t for t in trials if t.feasible and pred(t)]
    if not pool:
        return None
    return min(t.metrics.p99_e2e_ms for t in pool)


def evaluate(ctx: dict[str, Any]) -> dict[str, Any]:
    trials = ctx["trials"]
    rows: list[dict[str, Any]] = []

    # ---- E1 连续批处理 vs 静态批 -------------------------------------
    cont = _at_best_throughput(trials, lambda t: t.strategy.continuous)
    stat = _at_best_throughput(trials, lambda t: not t.strategy.continuous)
    if cont is None or stat is None:
        rows.append(_row(
            "E1", "连续批处理优于静态批",
            "开启 continuous batching 的策略应当比同空间里的静态批策略吞吐更高",
            "比较可行域内「连续批」与「静态批」各自的最高吞吐",
            INCONCLUSIVE, "两组里至少一组没有可行点，无法比较"))
    else:
        d = (cont.metrics.throughput_tps / stat.metrics.throughput_tps - 1.0) * 100
        rows.append(_row(
            "E1", "连续批处理优于静态批",
            "开启 continuous batching 的策略应当比同空间里的静态批策略吞吐更高",
            "比较可行域内「连续批」与「静态批」各自的最高吞吐",
            HOLDS if d > 0 else FALSIFIED,
            f"连续 {cont.metrics.throughput_tps:.1f} vs "
            f"静态 {stat.metrics.throughput_tps:.1f} tps（{d:+.1f}%）",
            {"continuous_tps": cont.metrics.throughput_tps,
             "static_tps": stat.metrics.throughput_tps,
             "delta_pct": d}))

    # ---- E2 投机解码的净收益（**草稿显存已计入**）----------------------
    spec = _at_best_throughput(trials, lambda t: t.strategy.spec_depth > 0)
    nospec = _at_best_throughput(trials, lambda t: t.strategy.spec_depth == 0)
    spec_lo = _min_p99(trials, lambda t: t.strategy.spec_depth > 0)
    nospec_lo = _min_p99(trials, lambda t: t.strategy.spec_depth == 0)
    if spec is None or nospec is None:
        rows.append(_row(
            "E2", "投机解码在计入草稿显存后仍为净收益",
            "草稿模型要占显存、会挤掉 KV 预算 —— 加上这笔账之后，"
            "投机解码应当仍然是净收益（P99 更低）",
            "同吞吐口径：比较两组**最高吞吐点**的 P99；"
            "另报「最低 P99」（牺牲吞吐换尾巴）",
            INCONCLUSIVE, "两组里至少一组没有可行点，无法比较"))
    else:
        d = (spec.metrics.p99_e2e_ms / nospec.metrics.p99_e2e_ms - 1.0) * 100
        extra = ""
        if spec_lo is not None and nospec_lo is not None:
            extra = (f"；最低 P99：带投机 {spec_lo:.0f} vs 不带 {nospec_lo:.0f}"
                     f"（{'同向' if (spec_lo < nospec_lo) == (d < 0) else '⚠️ 反向'}）")
        rows.append(_row(
            "E2", "投机解码在计入草稿显存后仍为净收益",
            "草稿模型要占显存、会挤掉 KV 预算 —— 加上这笔账之后，"
            "投机解码应当仍然是净收益（P99 更低）",
            "同吞吐口径：比较两组**最高吞吐点**的 P99；"
            "另报「最低 P99」（牺牲吞吐换尾巴）",
            HOLDS if d < 0 else FALSIFIED,
            f"同吞吐口径：带投机 P99 {spec.metrics.p99_e2e_ms:.0f} ms vs "
            f"不带 {nospec.metrics.p99_e2e_ms:.0f} ms（{d:+.1f}%）" + extra,
            {"spec_p99_ms": spec.metrics.p99_e2e_ms,
             "nospec_p99_ms": nospec.metrics.p99_e2e_ms,
             "delta_pct": d,
             "spec_min_p99_ms": spec_lo,
             "nospec_min_p99_ms": nospec_lo,
             "spec_tps": spec.metrics.throughput_tps,
             "nospec_tps": nospec.metrics.throughput_tps}))

    # ---- E3 分块 prefill 保护 decode ----------------------------------
    #: ⚠️ 主判据是**受控 A/B**（固定其余 9 维，只变 `prefill_chunk`），
    #: 不是「比两组各自的最优点」。后者是**混淆的**：两组最优点在其余
    #: 9 维上也不同，而且产物里 `chunk=0` 与 `chunk>0` 配成对的组数是 0。
    #: 混淆比较回答的是「两组各自能调到多好」，不是「chunk 的效应」。
    ab = ctx.get("chunk_ablation")
    chunked = _at_best_throughput(trials, lambda t: t.strategy.prefill_chunk > 0)
    full = _at_best_throughput(trials, lambda t: t.strategy.prefill_chunk == 0)
    if ab is not None and ab.get("best_chunk_p99_ms") is not None:
        f, b = ab["full_p99_ms"], ab["best_chunk_p99_ms"]
        d = (b / f - 1.0) * 100
        rows.append(_row(
            "E3", "分块 prefill 降低尾部延迟",
            "把 prefill 切成小块应当降低 P99（新请求的长 prefill 不再"
            "独占一步、把已在跑的 decode 拖住）",
            "**受控 A/B**：固定其余 9 维（基准 = 推荐策略），只扫 "
            "`prefill_chunk`；比 `chunk=0` 与最优分块档的 P99",
            HOLDS if d < 0 else FALSIFIED,
            f"受控 A/B（基准 {ab['base_sid']}）：整块 chunk=0 P99 {f:.0f} ms "
            f"vs 最优分块 chunk={ab['best_chunk']} {b:.0f} ms（{d:+.1f}%）",
            {"full_p99_ms": f, "best_chunk": ab["best_chunk"],
             "best_chunk_p99_ms": b, "delta_pct": d,
             "full_throughput_tps": ab["full_throughput_tps"],
             "best_chunk_throughput_tps": ab["best_chunk_throughput_tps"],
             "sweep_p99_ms": ab["p99_e2e_ms"]}))
    elif chunked is None or full is None:
        rows.append(_row(
            "E3", "分块 prefill 降低尾部延迟",
            "把 prefill 切成小块应当降低 P99（新请求的长 prefill 不再"
            "独占一步、把已在跑的 decode 拖住）",
            "受控 A/B 不可用时的退路：比较可行域内两组各自的最优点",
            INCONCLUSIVE,
            "受控 A/B 跑不了（推荐策略非连续批），且可行域里至少一组"
            "没有可行点 —— 无法比较"))
    else:
        d = (chunked.metrics.p99_e2e_ms / full.metrics.p99_e2e_ms - 1.0) * 100
        chunked_lo = _min_p99(trials, lambda t: t.strategy.prefill_chunk > 0)
        full_lo = _min_p99(trials, lambda t: t.strategy.prefill_chunk == 0)
        rows.append(_row(
            "E3", "分块 prefill 降低尾部延迟",
            "把 prefill 切成小块应当降低 P99（新请求的长 prefill 不再"
            "独占一步、把已在跑的 decode 拖住）",
            "⚠️ **受控 A/B 跑不了**，退回到「比两组各自的最优点」—— "
            "这个比较是**混淆的**，结论不可当因果用",
            INCONCLUSIVE,
            f"受控 A/B 不可用。混淆比较（仅供参考）：同吞吐口径 分块 "
            f"{chunked.metrics.p99_e2e_ms:.0f} vs 整块 "
            f"{full.metrics.p99_e2e_ms:.0f} ms（{d:+.1f}%）；"
            f"最低 P99 分块 {chunked_lo:.0f} vs 整块 {full_lo:.0f}",
            {"chunked_p99_ms": chunked.metrics.p99_e2e_ms,
             "full_p99_ms": full.metrics.p99_e2e_ms, "delta_pct": d,
             "chunked_min_p99_ms": chunked_lo,
             "full_min_p99_ms": full_lo,
             "confounded": True}))

    # ---- E4 两条约束都 binding ----------------------------------------
    lad = ctx["ladder"]
    lb, vb = bool(lad["latency_binding"]), bool(lad["vram_binding"])
    if lb and vb:
        rows.append(_row(
            "E4", "P99 与 VRAM 两条约束都真的绑住",
            "两条约束都应当 binding —— 放松任一条都会让可行集变大",
            "沿两条轴各放松 5 档，看可行点数是否增长",
            HOLDS, "两条轴放松后可行点数都增长了"))
    elif lb or vb:
        which = "P99" if lb else "VRAM"
        other = "VRAM" if lb else "P99"
        rows.append(_row(
            "E4", "P99 与 VRAM 两条约束都真的绑住",
            "两条约束都应当 binding —— 放松任一条都会让可行集变大",
            "沿两条轴各放松 5 档，看可行点数是否增长",
            FALSIFIED,
            f"只有 {which} binding；放松 {other} 一个点都不多 —— "
            f"{other} 这条约束在当前工作点上没有作用",
            {"latency_binding": lb, "vram_binding": vb}))
    else:
        rows.append(_row(
            "E4", "P99 与 VRAM 两条约束都真的绑住",
            "两条约束都应当 binding —— 放松任一条都会让可行集变大",
            "沿两条轴各放松 5 档，看可行点数是否增长",
            FALSIFIED, "两条约束都不 binding —— 可行域完全由空间本身决定",
            {"latency_binding": lb, "vram_binding": vb}))

    # ---- E5 搜索优于随机基线 ------------------------------------------
    gain = float(ctx["search_gain_over_random"])
    #: ⚠️ 这条期望**在两个指标上给出相反的结论**，所以两个都要报。
    #: 超体积（多样性 × 位置）：随机赢。最低 P99（单点质量）：搜索器赢。
    #: 只报一个会让「搜索有没有用」变成一个由指标选择决定的结论 ——
    #: 而那不是一条读数，那是一个选择。
    srows = ctx.get("searcher_rows") or []
    by_p99 = {r["searcher"]: r.get("best_p99_ms") for r in srows}
    p99_vals = [v for v in by_p99.values() if v is not None]
    best_p99 = min(p99_vals) if p99_vals else None
    rand_p99 = by_p99.get("random")
    #: 搜索器里最好的那个（不含随机基线）的最低 P99。
    others = [v for k, v in by_p99.items()
              if k != "random" and v is not None]
    search_p99 = min(others) if others else None
    wins_on_p99 = (search_p99 is not None and rand_p99 is not None
                   and search_p99 < rand_p99)
    p99_note = ""
    if search_p99 is not None and rand_p99 is not None:
        verdict = "搜索器更好" if wins_on_p99 else "随机更好"
        #: ⚠️ 诚实限定：这是**跨组比最小值**，而三组的可行点数不等
        #: （点多的那组天然更容易取到更小的最小值）。所以这个方向本身
        #: 不足以定论 —— 除非它是**逆着**样本量走的，那才有说服力。
        #: 把这一点写出来，而不是只报一个好看的数字。
        n_by = {r["searcher"]: r.get("n_feasible") for r in srows}
        smallest = min((k for k, v in n_by.items() if v is not None),
                       key=lambda k: n_by[k], default=None)
        against_n = (smallest is not None and smallest != "random"
                     and search_p99 < rand_p99)
        p99_note = (f"；但最低 P99：搜索器 {search_p99:.0f} ms vs "
                    f"随机 {rand_p99:.0f} ms（{verdict}"
                    + ("；且可行点最少的那组正是搜索器 —— 方向逆着样本量，"
                       "所以不是「点多所以最小值小」" if against_n else
                       "；⚠️ 但这是跨组比最小值，可行点数不等，"
                       "方向与样本量一致时不能当定论") + "）")
    rows.append(_row(
        "E5", "搜索优于随机基线",
        "进化 / 贝叶斯搜索应当在同一个评估预算下拿到比随机更大的超体积",
        "共用参考点，比较各搜索器可行前沿的超体积 / 随机基线超体积；"
        "同时比较各搜索器的**最低 P99**（另一个指标）",
        HOLDS if gain > 1.0 else FALSIFIED,
        f"超体积：最优搜索器 / 随机 = {gain:.4f}{p99_note}",
        {"gain": gain, "best_p99_ms_by_searcher": by_p99,
         "best_p99_overall_ms": best_p99, "search_wins_on_p99": wins_on_p99}))

    # ---- E6 自适应的三条读数 ------------------------------------------
    ad = ctx.get("adaptive")
    if not ad or not ad.get("comparisons"):
        rows.append(_row(
            "E6", "自适应在扰动下更好、稳态下略差",
            "闭环控制器应当用稳态吞吐换取突发场景的尾部延迟",
            "同一策略跑「固定 vs 自适应」，比较吞吐差 / P99 差 / 切换次数",
            INCONCLUSIVE, "没有对照场景"))
    else:
        cmps = [c for c in ad["comparisons"]
                if c.get("p99_delta_pct") is not None]
        if not cmps:
            rows.append(_row(
                "E6", "自适应在扰动下更好、稳态下略差",
                "闭环控制器应当用稳态吞吐换取突发场景的尾部延迟",
                "同一策略跑「固定 vs 自适应」，比较吞吐差 / P99 差 / 切换次数",
                INCONCLUSIVE,
                "所有场景的 P99 相对变化都算不出来（分母为 0 或非有限）"))
        else:
            #: ⚠️ 「最差场景」必须在**扰动**场景里取，不能连稳态一起取。
            #: 稳态下自适应本来就可能略差（它在动，固定策略不动），
            #: 把它算进「最好的改善」会让判据变成恒真的 ——
            #: 只要有一个稳态对照，它就可能成为「最差」。
            disturbed = [c for c in cmps if c["scenario"] != "steady"]
            if not disturbed:
                rows.append(_row(
                    "E6", "自适应在扰动下更好、稳态下略差",
                    "闭环控制器应当用稳态吞吐换取扰动场景的尾部延迟",
                    "同一策略跑「固定 vs 自适应」，比较吞吐差 / P99 差 / 切换次数",
                    INCONCLUSIVE, "只有稳态对照，没有扰动场景可比"))
            else:
                worst = min(disturbed, key=lambda c: c["p99_delta_pct"])
                steady = [c for c in cmps if c["scenario"] == "steady"
                          and c.get("throughput_delta_pct") is not None]
                thr_delta = (sum(c["throughput_delta_pct"] for c in steady)
                             / len(steady)) if steady else None
                n_sw = int(ad["n_switches"])
                #: 两类扰动各自的改善幅度 —— 用来分辨「只对突发有效」
                #: 还是「对持续超载也有效」。只报一个最小值的话，
                #: 一个只会在突发下动的控制器看起来和好控制器一样。
                by_kind: dict[str, list[float]] = {}
                for c in disturbed:
                    by_kind.setdefault(str(c.get("kind", "?")), []).append(
                        c["p99_delta_pct"])
                kind_txt = "，".join(
                    f"{k} 最好 {min(v):+.1f}%"
                    for k, v in sorted(by_kind.items()))
                if n_sw == 0:
                    rows.append(_row(
                        "E6", "自适应在扰动下更好、稳态下略差",
                        "闭环控制器应当用稳态吞吐换取扰动场景的尾部延迟",
                        "同一策略跑「固定 vs 自适应」，"
                        "比较吞吐差 / P99 差 / 切换次数",
                        FALSIFIED,
                        "策略切换次数为 0 —— 闭环从未动过，"
                        "此时前两条读数的差异不来自自适应",
                        {"n_switches": 0}))
                else:
                    verdict = (HOLDS if worst["p99_delta_pct"] < 0
                               else FALSIFIED)
                    rows.append(_row(
                        "E6", "自适应在扰动下更好、稳态下略差",
                        "闭环控制器应当用稳态吞吐换取扰动场景的尾部延迟",
                        "同一策略跑「固定 vs 自适应」，"
                        "比较吞吐差 / P99 差 / 切换次数",
                        verdict,
                        f"扰动场景 P99 最大改善 "
                        f"{worst['p99_delta_pct']:+.1f}%"
                        f"（{worst['scenario']}）；按类型 {kind_txt}；"
                        f"稳态吞吐差 "
                        f"{'—' if thr_delta is None else f'{thr_delta:+.1f}%'}，"
                        f"切换 {n_sw} 次",
                        {"n_switches": n_sw,
                         "steady_throughput_delta_pct": thr_delta,
                         "best_disturbed_p99_delta_pct": worst["p99_delta_pct"],
                         "p99_delta_by_kind": {k: min(v)
                                               for k, v in by_kind.items()}}))

    # ---- E7 KV 预算与吞吐的关系 ---------------------------------------
    by_kv: dict[int, list[float]] = {}
    for t in trials:
        if t.feasible:
            by_kv.setdefault(int(t.strategy.kv_budget_mb), []).append(
                t.metrics.throughput_tps)
    if len(by_kv) < 2:
        rows.append(_row(
            "E7", "KV 预算越大吞吐越高",
            "更大的 KV 预算允许更多并发，应当换到更高的吞吐",
            "按 kv_budget_mb 分组取可行点的最高吞吐，看是否单调不减",
            INCONCLUSIVE, "可行点覆盖的预算档位不足 2 个"))
    else:
        ks = sorted(by_kv)
        tops = [max(by_kv[k]) for k in ks]
        mono = all(tops[i + 1] >= tops[i] - 1e-9 for i in range(len(tops) - 1))
        rows.append(_row(
            "E7", "KV 预算越大吞吐越高",
            "更大的 KV 预算允许更多并发，应当换到更高的吞吐",
            "按 kv_budget_mb 分组取可行点的最高吞吐，看是否单调不减",
            HOLDS if mono else FALSIFIED,
            "预算→最高吞吐 " + ", ".join(
                f"{k}MB:{v:.0f}" for k, v in zip(ks, tops)),
            {"budget_mb": ks, "best_tps": tops}))

    # ---- E8 可行域内吞吐的散布（**结构性读数**）------------------------
    feas_thr = [t.metrics.throughput_tps for t in trials if t.feasible]
    if len(feas_thr) >= 2:
        lo, hi = min(feas_thr), max(feas_thr)
        rel = (hi - lo) / hi * 100 if hi > 0 else 0.0
        verdict = FALSIFIED if rel < 5.0 else HOLDS
        rows.append(_row(
            "E8", "可行域内吞吐有区分度",
            "（**开工时没想到的一条**）在固定到达率的排队系统里，"
            "只要系统跟得上，吞吐就等于到达率 —— 所以吞吐轴在可行域内"
            "可能几乎没有散布",
            "看可行点吞吐的相对跨度",
            verdict,
            f"可行点吞吐 {lo:.1f}..{hi:.1f} tps，相对跨度 {rel:.1f}%",
            {"min_tps": lo, "max_tps": hi, "relative_spread_pct": rel}))

    # ---- E9 前沿上的 batch_size 区分度 ---------------------------------
    front = ctx["frontier"]
    if front:
        bs = sorted({int(t.strategy.batch_size) for t in front})
        rows.append(_row(
            "E9", "batch_size 在前沿上有区分度",
            "批大小应当是一个真实的取舍维（更大批 ⇒ 更高吞吐、更低延迟，"
            "但更大显存），所以前沿上应当出现多个取值",
            "统计前沿点上 batch_size 的不同取值数",
            HOLDS if len(bs) >= 2 else FALSIFIED,
            f"前沿上出现 {len(bs)} 个 batch_size 取值：{bs}",
            {"batch_sizes": bs}))
    else:
        rows.append(_row(
            "E9", "batch_size 在前沿上有区分度",
            "批大小应当是一个真实的取舍维",
            "统计前沿点上 batch_size 的不同取值数",
            INCONCLUSIVE, "没有前沿点"))

    # ---- E10 roofline 的 max() 让 batch 收益饱和 -----------------------
    hw, dv = ctx["hw"], ctx["dv"]
    times = []
    for b in (1, 2, 4, 8, 16, 32, 64, 128):
        kv = b * 512
        step = M.decode_step_s(hw, dv, b, kv)
        times.append((b, step, step / b * 1000.0))
    per_tok = [x[2] for x in times]
    saturated = per_tok[-1] > per_tok[-2] * 0.98
    rows.append(_row(
        "E10", "roofline 的 max() 使 batch 收益最终饱和",
        "decode 每 token 耗时随 batch 下降，但在访存项成为主导后"
        "不再改善 —— 本模型应当能测到这个拐点",
        "固定每请求上下文 512 token，扫 batch ∈ {1..128}，"
        "看每-token 耗时是否单调下降、以及是否饱和",
        HOLDS if saturated else FALSIFIED,
        "每-token 耗时 " + ", ".join(
            f"b{b}:{v:.2f}ms" for b, _s, v in times),
        {"per_token_ms": {str(b): v for b, _s, v in times}}))

    # ---- E11 α 是敏感性轴 ---------------------------------------------
    rows.append(_alpha_sensitivity(ctx))

    n_fal = sum(1 for r in rows if r["verdict"] == FALSIFIED)
    n_inc = sum(1 for r in rows if r["verdict"] == INCONCLUSIVE)
    return {
        "n": len(rows),
        "n_holds": len(rows) - n_fal - n_inc,
        "n_falsified": n_fal,
        "n_inconclusive": n_inc,
        "rows": rows,
    }


def _alpha_sensitivity(ctx: dict[str, Any]) -> dict[str, Any]:
    """把草稿接受率 α 扫一遍：结论是不是只在某一个 α 上成立。

    ⚠️ `DRAFT_SPECS` 里的 α 是**假设**，不是测量。一个只在
    α=0.70 上成立的「投机深度取 4」结论，在真实任务上（α 可能只有 0.4）
    会直接反过来。所以必须把 α 当敏感性轴扫，并把结果写进报告。
    """
    s = ctx.get("recommended_strategy")
    if s is None or s.spec_depth == 0:
        return _row(
            "E11", "α 是敏感性轴（结论不能只在某一个 α 上成立）",
            "投机解码的全部收益来自草稿接受率 α，而 α 是假设值",
            "扫 α ∈ {0.4, 0.55, 0.7, 0.85} 重算推荐策略的吞吐",
            INCONCLUSIVE, "推荐策略不使用投机解码，α 对它无影响")
    original = dict(M.DRAFT_SPECS)
    out: list[dict[str, Any]] = []
    try:
        ratio = original[s.draft_model][0]
        for alpha in (0.40, 0.55, 0.70, 0.85):
            M.DRAFT_SPECS[s.draft_model] = (ratio, alpha)
            tr = simulate.simulate(s, ctx["reqs"], ctx["hw"], ctx["ms"],
                                   ctx["dv"], ctx["cfg"])
            m = metrics_mod.compute(tr, s, ctx["hw"], ctx["dv"], ctx["cfg"],
                                    ctx["reqs"])
            out.append({"alpha": alpha, "throughput_tps": m.throughput_tps,
                        "p99_e2e_ms": m.p99_e2e_ms})
    finally:
        M.DRAFT_SPECS.clear()
        M.DRAFT_SPECS.update(original)
    ts = [o["throughput_tps"] for o in out]
    spread = (max(ts) - min(ts)) / max(ts) * 100 if max(ts) > 0 else 0.0
    return _row(
        "E11", "α 是敏感性轴（结论不能只在某一个 α 上成立）",
        "投机解码的全部收益来自草稿接受率 α，而 α 是假设值",
        "扫 α ∈ {0.4, 0.55, 0.7, 0.85} 重算推荐策略的吞吐",
        HOLDS if spread > 5.0 else FALSIFIED,
        "α→吞吐 " + ", ".join(
            f"{o['alpha']:.2f}:{o['throughput_tps']:.0f}tps" for o in out)
        + f"（跨度 {spread:.1f}%）",
        {"sweep": out, "spread_pct": spread})
