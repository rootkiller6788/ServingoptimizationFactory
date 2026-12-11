"""编排：把「配置 → 请求流 → 搜索 → 前沿 → 阶梯 → 闭环 → 产物」串起来。

⚠️ 这个模块**只做编排**，不算任何指标。所有读数都来自
`metrics.compute(trace, ...)`，所有判定都来自 `constraints` / `pareto` /
`acceptance` / `invariants`。理由：一旦编排层也「顺手算一个数」，
那个数就和源文件里的那个数成了两份实现 —— 而分叉在产物里看不出来。

⚠️ **评估缓存按 `sid`**。同一个策略被两个搜索器提议到时，第二次
必须命中缓存而不是重跑 —— 重跑不仅是浪费，更糟的是它引入了一个
「同一策略两次读数可能不同」的机会，而那正是
`trials_sid_unique_and_sources_known` 要防的东西。

⚠️ 运行顺序是有依赖的，不能并行：
1. 先跑三个搜索器（共用一条请求流、一个预算、一个评估函数）
2. 合并后**统一** `annotate`（前沿必须在合并集合上算 ——
   每个搜索器各自算前沿的话，「谁的前沿更好」就没有共同分母）
3. 参考点**只算一次**，三个搜索器共用
4. 阶梯在合并后的 trials 上算（重判不重跑）
5. 闭环对照在**推荐策略**上跑
"""

from __future__ import annotations

import copy
import time
from dataclasses import replace
from typing import Any, NamedTuple

from . import (acceptance, adaptive, config, constraints, emit, expectations,
               invariants, lineage, metrics as metrics_mod, model, pareto,
               report, simulate, strategy as strat, visualize, workload)
from .schema import AXIS_DOMAIN, Strategy, Trial, objectives_of

#: 产物文件名（报告与对抗用例都引用这些常量，不许各写一遍字面量）
ARTIFACTS: dict[str, str] = {
    "strategy": "out/strategy.json",
    "frontier": "out/frontier.json",
    "frontier_csv": "out/frontier.csv",
    "trials_csv": "out/trials.csv",
    "trials": "out/trials.json",
    "searchers": "out/searchers.json",
    "ladder": "out/ladder.json",
    "adaptive": "out/adaptive.json",
    "expectations": "out/expectations.json",
    "acceptance": "out/acceptance.json",
    "invariants": "out/invariants.json",
    "lineage": "out/lineage.json",
    "config": "out/config.json",
    "workload": "out/workload.json",
    "space": "out/space.json",
    "report_claims": "out/report_claims.json",
    "report_sources": "out/report_sources.json",
    "report": "out/report.md",
}

class _Scenario(NamedTuple):
    """闭环对照的一个场景。

    ⚠️ `kind` 不是装饰性的字段 —— 它决定**用哪个扰动函数**，
    而这两个函数造出的是**结构不同**的负载：

    - `"burst"`：压中间一段、之后回到原速率 ⇒ 队列**先涨后落**（瞬时突发）
    - `"shift"`：压尾段、之后没有之后 ⇒ 队列**单调涨到结束**（持续超载）

    这两者必须同时存在，否则「闭环是不是真的在响应」这句话没有证据：
    只有突发场景时，一个「什么都不做」的控制器也能拿好看的读数
    （因为突发本来就会自己过去）；只有持续超载时，
    一个「一有积压就狂加批」的控制器也能拿好看的读数
    （因为超载下加批总是对的）。要区分它们，就得两个都有。
    """

    name: str
    kind: str                    # "steady" | "burst" | "shift"
    factor: float
    switch_frac: float | None    # 仅 "shift" 用；尾段从时间轴的哪一点开始


#: 闭环对照的场景表。
#:
#: ⚠️ 四个场景是**两两成对**选的，不是随手加的倍数：
#: - `steady` / `burst_3x` 是**瞬时**那一对（扰动会过去）
#: - `overload_2x` / `overload_3x` 是**持续**那一对（扰动不会过去）
ADAPTIVE_SCENARIOS: tuple[_Scenario, ...] = (
    _Scenario("steady", "steady", 1.0, None),
    _Scenario("burst_3x", "burst", 3.0, None),
    _Scenario("overload_2x", "shift", 2.0, 0.5),
    _Scenario("overload_3x", "shift", 3.0, 0.5),
)


def _scenario_stream(base_reqs: list[Any],
                     sc: _Scenario) -> list[Any]:
    """按场景造请求流。**只改到达时间，不换请求**。"""
    if sc.kind == "burst":
        return workload.burstify(base_reqs, sc.factor)
    if sc.kind == "shift":
        return workload.regime_shift(base_reqs, sc.factor,
                                     sc.switch_frac if sc.switch_frac
                                     is not None else 0.5)
    return list(base_reqs)


class _Evaluator:
    """带缓存的评估器。缓存键是 `sid` —— 同一策略只跑一次。"""

    def __init__(self, cfg: dict[str, Any], hw: Any, ms: Any, dv: Any,
                 reqs: list[Any]) -> None:
        self.cfg, self.hw, self.ms, self.dv, self.reqs = cfg, hw, ms, dv, reqs
        self.cache: dict[str, Trial] = {}
        self.n_sim = 0
        self.sim_seconds = 0.0

    def __call__(self, s: Strategy, source: str = "random",
                 reqs: list[Any] | None = None,
                 cfg: dict[str, Any] | None = None) -> Trial:
        stream = self.reqs if reqs is None else reqs
        use_cfg = self.cfg if cfg is None else cfg
        key = s.sid if (reqs is None and cfg is None) else f"{s.sid}@{id(stream)}"
        if key in self.cache:
            return self.cache[key]
        t0 = time.perf_counter()
        trace = simulate.simulate(s, stream, self.hw, self.ms, self.dv, use_cfg)
        m = metrics_mod.compute(trace, s, self.hw, self.dv, use_cfg, stream)
        self.n_sim += 1
        self.sim_seconds += time.perf_counter() - t0
        tid = f"t{self.n_sim:04d}"
        trial = constraints.make_trial(tid, s, m, use_cfg, source)
        if reqs is None and cfg is None:
            self.cache[key] = trial
        return trial


def _merge_trials(results: list[Any]) -> list[Trial]:
    """合并三个搜索器的 trials，**按 sid 去重**（保留第一次出现的来源）。"""
    seen: dict[str, Trial] = {}
    for res in results:
        for t in res.trials:
            seen.setdefault(t.strategy.sid, t)
    return list(seen.values())


def _searcher_rows(results: list[Any], ref: list[float],
                   merged: list[Trial]) -> list[dict[str, Any]]:
    """每个搜索器一行的对照读数。

    ⚠️ 超体积**共用参考点**。各自算参考点的话，
    「A 的超体积 > B」里会混进「A 的参考点更宽松」。
    """
    rows: list[dict[str, Any]] = []
    for res in results:
        pool = [t for t in res.trials if t.feasible]
        objs = [objectives_of(t.metrics) for t in pool]
        front_objs = _front_objs(objs)
        rows.append({
            "searcher": res.searcher,
            "budget": res.budget,
            "n_evaluated": res.n_evaluated,
            "n_proposed": res.n_proposed,
            "n_duplicates": res.n_duplicates,
            "duplicate_frac": (res.n_duplicates / res.n_proposed
                               if res.n_proposed else 0.0),
            "n_feasible": len(pool),
            "n_frontier": len(front_objs),
            "hypervolume": pareto.hypervolume(front_objs, ref),
            "best_throughput_tps": (max((t.metrics.throughput_tps
                                         for t in pool), default=0.0)),
            # ⚠️ 没有可行点时 `min(..., default=nan)` 会给出 NaN，
            # 而 NaN 不是合法 JSON —— 这里显式记成 `None`（= 算不出来）。
            "best_p99_ms": (min((t.metrics.p99_e2e_ms for t in pool))
                            if pool else None),
            "n_sid_unique": len({t.strategy.sid for t in res.trials}),
        })
    return rows


def _front_objs(objs: list[tuple[float, float, float]]
                ) -> list[tuple[float, float, float]]:
    if not objs:
        return []
    ranks = pareto.fast_non_dominated_sort(objs)
    return [o for o, r in zip(objs, ranks) if r == 0]


def _adaptive_experiment(ev: _Evaluator, bases: list[tuple[str, Strategy]],
                         cfg: dict[str, Any]) -> dict[str, Any]:
    """闭环对照：同一批请求，固定 vs 自适应。

    ⚠️ **至少要有两个基准**，这是被实测逼出来的：
    如果只用「推荐策略」当基准，而它恰好已经是最保守的
    （`batch_size == adaptive.min_batch`），控制器**无处可缩**，
    切换次数为 0 —— 而那会被误读成「闭环是死的」。
    加上一个**激进的基准**（可行域内吞吐最高的那个，批通常很大），
    才能看出闭环在两种起点上分别做了什么。

    ⚠️ 两组**走同一条代码路径**（都传 controller，只是对照组是
    `FixedController`）。如果对照组走「不传 controller」的分支，
    两组之间除了「有没有自适应」还差着「有没有经过 controller 的
    参数字典」这一层，差异就不干净了。
    """
    base_reqs = ev.reqs
    comparisons: list[dict[str, Any]] = []
    all_switches: list[dict[str, Any]] = []
    total_probes = 0
    total_abstain = 0
    total_skip_quiet = 0
    total_skip_growing = 0

    for label, base in bases:
        for sc in ADAPTIVE_SCENARIOS:
            stream = _scenario_stream(base_reqs, sc)
            summary = workload.summarize(cfg, stream)

            fixed_ctrl = adaptive.FixedController(base)
            t_fixed = simulate.simulate(base, stream, ev.hw, ev.ms, ev.dv,
                                        cfg, controller=fixed_ctrl)
            m_fixed = metrics_mod.compute(t_fixed, base, ev.hw, ev.dv, cfg,
                                          stream)

            ad_ctrl = adaptive.AdaptiveController(base, cfg)
            t_ad = simulate.simulate(base, stream, ev.hw, ev.ms, ev.dv, cfg,
                                     controller=ad_ctrl)
            m_ad = metrics_mod.compute(t_ad, base, ev.hw, ev.dv, cfg, stream)

            cmp_row = adaptive.compare(m_fixed, m_ad, ad_ctrl.switches, cfg)
            cmp_row["base"] = label
            cmp_row["base_sid"] = base.sid
            cmp_row["scenario"] = sc.name
            cmp_row["kind"] = sc.kind
            cmp_row["factor"] = sc.factor
            cmp_row["switch_frac"] = sc.switch_frac
            cmp_row["offered_load_rps"] = summary["offered_load_rps"]
            cmp_row["n_probes"] = ad_ctrl.n_probes
            #: 弃权/跳过次数必须进产物：它们是「控制器知道什么时候
            #: **不该**动」的证据。只报切换次数会把「谨慎」读成「迟钝」，
            #: 把「测了个没信号的量」读成「已经收敛」。
            cmp_row["n_abstain"] = ad_ctrl.n_abstain
            cmp_row["n_skip_quiet"] = ad_ctrl.n_skip_quiet
            cmp_row["n_skip_growing"] = ad_ctrl.n_skip_growing
            cmp_row["n_abstain_uneven"] = ad_ctrl.n_abstain_uneven
            cmp_row["converged"] = bool(ad_ctrl.converged)
            cmp_row["final_chunk"] = ad_ctrl.ladder[ad_ctrl.arm]
            cmp_row["base_chunk"] = int(base.prefill_chunk)
            comparisons.append(cmp_row)
            for sw in ad_ctrl.switches:
                all_switches.append({"base": label, "scenario": sc.name, **sw})
            total_probes += ad_ctrl.n_probes
            total_abstain += ad_ctrl.n_abstain
            total_skip_quiet += ad_ctrl.n_skip_quiet
            total_skip_growing += ad_ctrl.n_skip_growing

    return {
        "bases": [{"label": lbl, "sid": s.sid, "batch_size": s.batch_size}
                  for lbl, s in bases],
        "scenarios": [sc.name for sc in ADAPTIVE_SCENARIOS],
        "scenario_kinds": {sc.name: sc.kind for sc in ADAPTIVE_SCENARIOS},
        "comparisons": comparisons,
        "n_switches": len(all_switches),
        "n_probes": total_probes,
        "n_abstain": total_abstain,
        "n_skip_quiet": total_skip_quiet,
        "n_skip_growing": total_skip_growing,
        "switches": all_switches[:128],
        "note": ("对照的两组**共用同一批请求**，只改到达时间来制造扰动 —— "
                 "连请求集都不换，差异才干净。"
                 "场景分两类：`burst` 压中间一段、之后回到原速率（队列先涨后落），"
                 "`shift` 压尾段、之后没有之后（队列单调涨到结束）。"
                 "两类都要有，否则「控制器分得清突发与超载」这句话没有证据。"
                 "「推荐策略」这个基准常常已经是最保守的，控制器在它上面"
                 "无处可缩；所以还加了一个激进基准和一个**刻意调坏**的基准 —— "
                 "后者用来证明闭环**能**动（见 `_adaptive_bases` 的说明）。"),
    }


def _chunk_ablation(rec: Trial | None, feas: list[Trial], reqs: list[Any],
                    hw: Any, ms: Any, dv: Any, cfg: dict[str, Any],
                    known: dict[str, Trial] | None = None
                    ) -> dict[str, Any] | None:
    """受控 A/B：固定其余 9 维，只扫 `prefill_chunk`。

    ⚠️ **为什么必须在流水线里做这件事**：E3 问的是「分块 prefill **是否**
    降低尾部延迟」—— 这是一个**因果**问题。而「在可行域里比两组各自的
    最优点」**回答不了它**：两组的最优点在其余 9 个维度上也不同。

    实测：182 个可行点里，`chunk=0` 与 `chunk>0` 在其余 9 维上配成对的
    组数是 **0** —— 产物里根本不存在受控对照。没有受控对照时，
    「两组各自的最优」比出来的是「两组各自能调到多好」，不是
    「chunk 的效应」。这是**口径**问题，不是精度问题。

    基准取**推荐策略**（`rec`）。若推荐策略不是连续批（那样 chunk 只能
    是 0，扫描退化成单点），返回 `None` —— 调用方必须把它当成
    「这次测不了」，而不是当成「测了、没差别」。
    """
    if rec is None or not rec.strategy.continuous:
        return None
    base = rec.strategy
    chunks = AXIS_DOMAIN["prefill_chunk"]
    p99: dict[str, float] = {}
    thr: dict[str, float] = {}
    #: 搜索阶段已经在**同一条请求流、同一份配置**下评估过的策略，
    #: 其指标是确定性的，可以直接复用 —— 重跑只会花同样的时间得到同样的数。
    #: 推荐策略本身必然在已知集合里（它就是搜索产出的 trial），
    #: 其余 chunk 变体命中与否取决于搜索是否恰好走过。
    known = known or {}
    for c in chunks:
        s = replace(base, prefill_chunk=int(c))
        hit = known.get(s.sid)
        if hit is not None:
            m = hit.metrics
        else:
            trace = simulate.simulate(s, reqs, hw, ms, dv, cfg)
            m = metrics_mod.compute(trace, s, hw, dv, cfg, reqs)
        p99[str(c)] = m.p99_e2e_ms
        thr[str(c)] = m.throughput_tps
    full = p99.get("0")
    chunked = {k: v for k, v in p99.items() if k != "0"}
    best_chunk = min(chunked, key=lambda k: chunked[k]) if chunked else None
    return {
        "base_sid": base.sid,
        "chunks": [int(c) for c in chunks],
        "p99_e2e_ms": p99,
        "throughput_tps": thr,
        "full_p99_ms": full,
        "best_chunk": int(best_chunk) if best_chunk is not None else None,
        "best_chunk_p99_ms": chunked[best_chunk] if best_chunk else None,
        "best_chunk_throughput_tps": thr[best_chunk] if best_chunk else None,
        "full_throughput_tps": thr.get("0"),
    }


def _adaptive_bases(feas: list[Trial], rec: Trial | None
                    ) -> list[tuple[str, Strategy]]:
    """闭环对照的基准。三个，各有各的用处：

    - `recommended` —— 搜索器给出的推荐点（膝点）。
    - `aggressive` —— 可行域内吞吐最高的点（批通常很大）。
    - `mistuned` —— **刻意构造的坏基准**：把推荐点的 `prefill_chunk`
      推到阶梯的**最差一端**。

    ⚠️ 前两个基准回答「闭环在正常起点上会不会乱动」，
    第三个回答「闭环**能不能**动」。第三个是必需的，而且不是凑数：

    离线搜索如果已经选对了档位，闭环**本来就没有活可干**，切换次数会是 0。
    而「切换次数为 0」与「闭环是死的」在产物里长得一模一样，
    所以必须有一个**已知它应该动**的基准，否则
    `min_policy_switches` 这条门槛是恒真的 —— 一条永远绿的判据
    与没有判据无法区分。

    ⚠️ `mistuned` 是**构造出来的**，不是搜索的产物，报告里必须写明。
    它对应的真实情形是「离线空间漏掉了好档位」——
    本项目就发生过：`AXIS_DOMAIN` 原先是 `(0,256,512,1024)`，
    好区整个落在网格缝里，那时搜索出来的最好档位就是 256。
    """
    out: list[tuple[str, Strategy]] = []
    if rec is not None:
        out.append(("recommended", rec.strategy))
    agg = constraints.best_feasible(feas) if feas else None
    if agg is not None and all(agg.strategy.sid != s.sid for _l, s in out):
        out.append(("aggressive", agg.strategy))
    if rec is not None:
        ladder = adaptive.chunk_ladder(int(rec.strategy.prefill_chunk))
        cur = int(rec.strategy.prefill_chunk)
        #: 「调坏」= 推到**离现任档最远的那一端**。
        #: ⚠️ 第一版这里硬编码了 `abs(c - 128)`，暗含「128 是最优」。
        #: 那个假设后来被跨流实测推翻了（真正的好区是 80~96），
        #: 而硬编码的判据**不会跟着测量改** —— 报告里那句「刻意调坏」
        #: 会悄悄变成「刻意调到一个其实不错的位置」，而且看不出来。
        #: 换成「离现任档最远」：它不依赖任何关于最优位置的假设，
        #: 所以任何一次空间改动都不会让它失效。
        worst = max(ladder, key=lambda c: abs(c - cur))
        if worst != cur:
            bad = replace(rec.strategy, prefill_chunk=worst)
            if all(bad.sid != s.sid for _l, s in out):
                out.append(("mistuned", bad))
    return out


def _recommended(frontier: list[Trial]) -> Trial | None:
    """推荐点 = 前沿上的**膝点**（归一化后离理想点最近）。"""
    if not frontier:
        return None
    objs = [objectives_of(t.metrics) for t in frontier]
    ki = pareto.knee_index(objs)
    return frontier[ki] if ki >= 0 else frontier[0]


def run(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """跑完整条流水线，落盘全部产物，返回汇总。

    ⚠️ **没有 `out_dir` 参数，这是刻意的。** 曾经有一个，但它是个**假的**：
    `ARTIFACTS` 里写的是字面量 `out/xxx.json`，而 `emit` 又把相对路径
    锚到项目根 —— 于是 `out_dir` 只影响 `prune_out_dir`，
    产物**照样写进 `out/`**。表现是「先清空 A 目录，再往 B 目录写」，
    而两次运行都不会报错。一个会静默写错地方的开关比没有开关危险，
    所以删掉：产物只有一个规范位置，报告与对抗用例也都只读它。
    """
    t_start = time.perf_counter()

    # ---- 0. 配置：一致性保险丝先响 --------------------------------
    mismatches = config.assert_defaults_match_file()
    if mismatches:
        raise config.ConfigError(
            "DEFAULTS 与 configs/default.json 不一致：\n  "
            + "\n  ".join(mismatches))
    cfg = config.load_config() if cfg is None else copy.deepcopy(cfg)
    problems = config.validate(cfg) + config.cross_constraints(cfg)
    if problems:
        raise config.ConfigError("配置不成立：\n  " + "\n  ".join(problems))

    # ---- 1. 部署 --------------------------------------------------
    hw = model.load_hardware(cfg["deployment"]["hardware"],
                             cfg["paths"]["hardware_dir"])
    ms = model.load_model(cfg["deployment"]["model"],
                          cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    fits, why = model.weights_fit(hw, dv, "small")
    if not fits:
        raise config.ConfigError(f"部署不成立：{why}")

    # ---- 2. 请求流（**在搜索之前**，三个搜索器共用）------------------
    reqs = workload.generate(cfg)
    wl_summary = workload.summarize(cfg, reqs)
    ev = _Evaluator(cfg, hw, ms, dv, reqs)

    # ---- 3. 三个搜索器 --------------------------------------------
    searchers = strat_search_build(cfg)
    results = []
    for searcher in searchers:
        results.append(searcher_run(searcher, cfg, ev))

    merged = _merge_trials(results)

    # ---- 4. 前沿：在**合并集合**上算，参考点共用 --------------------
    pareto.annotate(merged, feasible_only=True)
    feas = [t for t in merged if t.feasible]
    ref = pareto.reference_point([objectives_of(t.metrics) for t in feas]
                                 or [(0.0, 0.0, 0.0)])
    frontier = pareto.frontier_of(merged)
    frontier_summary = pareto.frontier_summary(frontier, ref)
    search_rows = _searcher_rows(results, ref, merged)

    # ---- 5. 约束阶梯 ----------------------------------------------
    lad = constraints.ladder(merged, cfg)

    # ---- 6. 闭环对照 ----------------------------------------------
    rec = _recommended(frontier)
    adaptive_out: dict[str, Any] = {"comparisons": [], "n_switches": 0,
                                    "switches": [], "bases": []}
    bases = _adaptive_bases(feas, rec)
    if bases and cfg["adaptive"]["enabled"]:
        adaptive_out = _adaptive_experiment(ev, bases, cfg)

    # ---- 7. 期望 / 门槛 -------------------------------------------
    all_trials = list(merged)

    #: 受控 A/B：固定其余 9 维、只扫 `prefill_chunk`。
    #: ⚠️ **为什么必须在流水线里做**：E3 问的是「分块 prefill **是否**
    #: 降低尾部延迟」—— 这是一个**因果**问题。而「在可行域里比两组
    #: 各自的最优点」**回答不了它**：两组的最优点在其余 9 个维度上也
    #: 不同。实测：182 个可行点里，`chunk=0` 与 `chunk>0` 在其余 9 维上
    #: 配成对的组数是 **0** —— 也就是说产物里根本不存在受控对照。
    #: 没有受控对照时，「两组各自的最优」比出来的是「两组各自能调到
    #: 多好」，不是「chunk 的效应」。这是**口径**问题，不是精度问题。
    chunk_ablation = _chunk_ablation(rec, feas, reqs, hw, ms, dv, cfg,
                                     known=ev.cache)
    sid_unique = (len({t.strategy.sid for t in all_trials})
                  / len(all_trials)) if all_trials else 0.0
    baseline_hv = next((r["hypervolume"] for r in search_rows
                        if r["searcher"] == "random"), 0.0)
    best_hv = max((r["hypervolume"] for r in search_rows), default=0.0)
    gain = (best_hv / baseline_hv) if baseline_hv > 0 else 1.0
    #: ⚠️ 「最优 / 随机」**恒 >= 1**（随机基线本身就在候选里），
    #: 所以它只能当**读数**，不能当门槛。门槛用的是最差的那个搜索器。
    worst_gain = (min((r["hypervolume"] for r in search_rows), default=0.0)
                  / baseline_hv) if baseline_hv > 0 else 1.0
    #: 闭环的**最差一格** P99 退化。`None`（算不出来）按 0 处理 ——
    #: 算不出来的格不该把门槛判红，那会变成「缺数据 = 不达标」。
    regret = max([float(c["p99_delta_pct"]) for c in adaptive_out["comparisons"]
                  if c.get("p99_delta_pct") is not None] or [0.0])

    exp_ctx = {
        "trials": all_trials, "frontier": frontier, "ladder": lad,
        "adaptive": adaptive_out, "hw": hw, "ms": ms, "dv": dv, "cfg": cfg,
        "reqs": reqs, "recommended_strategy": None if rec is None
        else rec.strategy,
        "search_gain_over_random": gain,
        "searcher_rows": search_rows,
        "chunk_ablation": chunk_ablation,
    }
    exp_out = expectations.evaluate(exp_ctx)

    acc_ctx = {
        "cfg": cfg,
        "n_frontier_points": len(frontier),
        "n_feasible": len(feas),
        "search_gain_over_random": gain,
        "worst_searcher_gain_vs_random": worst_gain,
        "max_adaptive_regret_pct": regret,
        "n_duplicate_trials": _cross_duplicates(results),
        "n_adaptive_comparisons": len(adaptive_out["comparisons"]),
        "n_policy_switches": int(adaptive_out["n_switches"]),
        "n_controller_probes": int(adaptive_out["n_probes"]),
        "n_unaccounted_trials": acceptance.count_unaccounted(all_trials),
        "sid_unique_frac": sid_unique,
    }
    acc_out = acceptance.evaluate(acc_ctx)

    # ---- 8. 落盘（**在对抗用例之前**：用例要读 out/）-----------------
    removed = emit.prune_out_dir(cfg["paths"]["out_dir"], emit.OUT_SUFFIXES)
    space = strat.space_stats()
    lin = lineage.build(cfg, wl_summary, cfg["paths"]["out_dir"], extra={
        "n_simulations": ev.n_sim,
        "sim_seconds": round(ev.sim_seconds, 3),
        "pruned_stale_files": removed,
    })

    strategy_doc = _strategy_doc(cfg, hw, ms, dv, rec, frontier_summary,
                                 search_rows, ref)
    emit.write_json(ARTIFACTS["strategy"], strategy_doc)
    emit.write_json(ARTIFACTS["frontier"],
                    _frontier_doc(frontier, ref, frontier_summary))
    emit.write_csv(ARTIFACTS["frontier_csv"],
                   [_trial_row(t) for t in frontier], _TRIAL_COLUMNS)
    emit.write_csv(ARTIFACTS["trials_csv"],
                   [_trial_row(t) for t in all_trials], _TRIAL_COLUMNS)
    emit.write_json(ARTIFACTS["trials"],
                    {"n": len(all_trials),
                     "trials": [t.to_dict() for t in all_trials]})
    emit.write_json(ARTIFACTS["searchers"],
                    {"reference_point": ref, "rows": search_rows,
                     "baseline": "random",
                     "gain_over_baseline": gain})
    emit.write_json(ARTIFACTS["ladder"], lad)
    emit.write_json(ARTIFACTS["adaptive"], adaptive_out)
    emit.write_json(ARTIFACTS["expectations"], exp_out)
    emit.write_json(ARTIFACTS["acceptance"], acc_out)
    emit.write_json(ARTIFACTS["lineage"], lin)
    emit.write_json(ARTIFACTS["config"], cfg)
    emit.write_json(ARTIFACTS["workload"], wl_summary)
    emit.write_json(ARTIFACTS["space"], space)

    figs = visualize.emit_all(frontier, all_trials, lad, adaptive_out,
                              search_rows, cfg)

    # ---- 9. 报告 + 引用登记 ---------------------------------------
    # ⚠️ 报告在对抗用例**之前**生成，且**不引用** `out/invariants.json`。
    # 理由见 `report` 的模块文档：对抗用例里有一条是「报告引用必须与
    # 源文件一致」，它要读报告写出的登记；报告若再引用对抗用例的结果，
    # 两者互为前提，顺序上无解。破法就是这一行的顺序。
    claims, sources, report_text = report.build(cfg)
    emit.write_json(ARTIFACTS["report_claims"], {"claims": claims})
    emit.write_json(ARTIFACTS["report_sources"], sources)
    emit.write_text(ARTIFACTS["report"], report_text)

    # ---- 10. 对抗用例（读 out/）-----------------------------------
    inv_ctx = {
        "cfg": cfg, "hw": hw, "ms": ms, "dv": dv, "reqs": reqs,
        "workload_summary": wl_summary, "trials": all_trials,
        "search_rows": search_rows, "acceptance_ctx": acc_ctx,
        "lineage": lin, "expectations_ctx": exp_ctx,
        "probe_strategy": (rec.strategy if rec is not None
                           else Strategy(16, True, 256, 16, "fifo", 100000.0,
                                         1024, 0, "none", "always")),
    }
    inv_out = invariants.run_all(inv_ctx)
    inv_out["self_test"] = invariants.self_test(inv_ctx)
    emit.write_json(ARTIFACTS["invariants"], inv_out)

    elapsed = time.perf_counter() - t_start
    return {
        "ok": bool(acc_out["all_passed"] and inv_out["all_passed"]),
        "elapsed_s": elapsed,
        "n_simulations": ev.n_sim,
        "n_trials": len(all_trials),
        "n_feasible": len(feas),
        "n_frontier": len(frontier),
        "recommended_sid": "" if rec is None else rec.strategy.sid,
        "acceptance": acc_out,
        "invariants": inv_out,
        "expectations": exp_out,
        "artifacts": dict(ARTIFACTS),
    }


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------

_TRIAL_COLUMNS: tuple[str, ...] = (
    "tid", "source", "sid", "feasible", "violations", "rank", "on_frontier",
    "batch_size", "continuous", "prefill_chunk", "decode_batch", "priority",
    "max_wait_ms", "kv_budget_mb", "spec_depth", "draft_model", "admission",
    "throughput_rps", "throughput_tps", "p50_ttft_ms", "p99_ttft_ms",
    "p99_tpot_ms", "p99_e2e_ms", "vram_peak_mb", "kv_peak_mb",
    "gpu_busy_frac", "mean_batch", "n_done", "n_rejected", "n_kv_blocked",
    "n_decode_stalled", "n_overflow",
)


def _trial_row(t: Trial) -> dict[str, Any]:
    row: dict[str, Any] = {"tid": t.tid, "source": t.source,
                           "sid": t.strategy.sid, "feasible": t.feasible,
                           "violations": list(t.violations), "rank": t.rank,
                           "on_frontier": t.on_frontier}
    row.update({k: getattr(t.strategy, k) for k in t.strategy.to_dict()
                if k != "sid"})
    row.update(t.metrics.to_dict())
    return row


def _cross_duplicates(results: list[Any]) -> int:
    """被**多个搜索器**评估过的不同策略数（同一个策略评估两次 = 浪费预算）。"""
    seen: dict[str, set[str]] = {}
    for res in results:
        for t in res.trials:
            seen.setdefault(t.strategy.sid, set()).add(res.searcher)
    return sum(1 for v in seen.values() if len(v) > 1)


def _strategy_doc(cfg: dict[str, Any], hw: Any, ms: Any, dv: Any,
                  rec: Trial | None, fsum: dict[str, Any],
                  search_rows: list[dict[str, Any]], ref: list[float]
                  ) -> dict[str, Any]:
    """**主产物**：一份可以独立加载的调度策略 + 它的读数 + 复算所需的一切。

    ⚠️ 它必须**自包含**：`explain` 只读这一个文件就要能重建策略并
    复算指标。所以这里写进去的不只是结果，还有复算需要的全部输入
    （部署、请求流种子与参数、SLO）。
    """
    doc: dict[str, Any] = {
        "artifact": "serving-strategy",
        "schema_version": "1.0.0",
        "deployment": {"hardware": hw.to_dict(), "model": ms.to_dict()},
        "slo": dict(cfg["slo"]),
        "workload_params": copy.deepcopy(cfg["workload"]),
        "seed": int(cfg["seed"]),
        "objectives": [
            {"name": "throughput_tps", "direction": "max", "unit": "tok/s"},
            {"name": "p99_e2e_ms", "direction": "min", "unit": "ms"},
            {"name": "vram_peak_mb", "direction": "min", "unit": "MB"},
        ],
        "reference_point": ref,
        "frontier_summary": fsum,
        "searcher_gain_over_random": next(
            (r["hypervolume"] for r in search_rows), 0.0),
    }
    if rec is None:
        doc["strategy"] = None
        doc["metrics"] = None
        doc["note"] = "可行域为空 —— 没有任何策略同时满足两条约束"
        return doc
    doc["strategy"] = rec.strategy.to_dict()
    doc["metrics"] = rec.metrics.to_dict()
    doc["violations"] = list(rec.violations)
    doc["checksum"] = emit.fingerprint(
        {"strategy": rec.strategy.to_dict(), "slo": cfg["slo"],
         "workload_params": cfg["workload"]}, 16)
    return doc


def _frontier_doc(frontier: list[Trial], ref: list[float],
                  fsum: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_points": len(frontier),
        "reference_point": ref,
        "summary": fsum,
        "points": [t.to_dict() for t in frontier],
    }


def strat_search_build(cfg: dict[str, Any]) -> list[Any]:
    """按配置顺序建搜索器（**顺序即报告里的行序**）。"""
    from .search import build
    return build(list(cfg["search"]["searchers"]))


def searcher_run(searcher: Any, cfg: dict[str, Any], ev: _Evaluator) -> Any:
    """跑一个搜索器。评估函数在这里**注入**，搜索器不知道模拟器的存在。"""
    from .search import run_search

    def evaluate_fn(s: Strategy) -> Trial:
        return ev(s, source=searcher.name)

    return run_search(searcher, cfg, evaluate_fn)
