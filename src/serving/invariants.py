"""对抗用例：**阈值写在代码里，不在配置里**。

⚠️ 这些用例回答的不是「这次跑得够不够好」（那是 `acceptance` 的门槛），
而是「**这套实现有没有坏**」。所以它们的阈值**故意不可配置** ——
一旦某个用例红了，正确做法是去修代码，而不是去配置里把它关掉。
把阈值放进配置的那一刻，它就变成了一条「可以拔掉的保险丝」。

⚠️ **每一条都必须能红。** 这是本模块最容易被忽略的要求：
一条永远绿的用例，与没有用例在产物里长得一模一样。
所以：
- 每条用例都自带一个「**反例**」（`_can_fail` 里构造一个必须让它红的输入）
- `self_test()` 逐个跑反例，任何一条用例在反例下仍然绿，就报出来
- 这一步在 `run` 里**每次都跑**，结果进 `out/invariants.json`

⚠️ 特别地，有几条是**防「恒真判据」**的元用例：
- `simulation_strategy_sensitive`：确定性很容易满足 ——
  一个**完全忽略策略**的模拟器也是确定性的。所以必须同时断言
  「不同策略给出不同 trace」，否则那条确定性用例什么都没防住。
- `constraint_ladder_monotone`：阶梯单调也容易满足 ——
  一个**永远返回同样可行集**的 `_reassess` 也是单调的。
  所以必须同时断言「至少有一档真的变了」。
- `acceptance_thresholds_can_fail`：把每个门槛的阈值设成不可能满足的值，
  它必须变红。否则那个门槛是装饰品。
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from . import acceptance, config, constraints, emit, metrics as metrics_mod
from . import model as M
from . import objective, pareto, simulate, strategy as strat, workload
from .schema import (AXIS_DOMAIN, Strategy, nearest_rank, objectives_of,
                     trial_sort_key)

#: 用例注册表：`名字 → 函数`。函数返回 `(通过?, 说明)`。
CASES: dict[str, Callable[[dict[str, Any]], tuple[bool, str]]] = {}


def case(name: str) -> Callable:
    def deco(fn: Callable[[dict[str, Any]], tuple[bool, str]]):
        CASES[name] = fn
        return fn
    return deco


# --------------------------------------------------------------------------
# 1. 请求流：与策略无关，与部署无关
# --------------------------------------------------------------------------


@case("workload_seed_ignores_strategy_and_deployment")
def _workload_seed(ctx: dict[str, Any]) -> tuple[bool, str]:
    """请求流的种子**只能**由 `seed` 与 `workload` 决定。

    这是「所有策略面对同一条请求流」这条性质的唯一保证点。
    混进 `deployment` 或任何策略参数，可比性就没了 —— 而后果是
    两个策略的 P99 差异里同时含「调度更好」和「运气更好」，无法分离。
    """
    base = ctx["cfg"]
    a = workload.workload_seed(base)
    b = workload.workload_seed(config.deep_merge(
        base, {"deployment": {"model": "dense-1b", "hardware": "a100-40g"}}))
    c = workload.workload_seed(config.deep_merge(
        base, {"slo": {"p99_e2e_ms_max": 1.0}, "search": {"budget": 7}}))
    if not (a == b == c):
        return False, f"种子随非 workload 字段变化：{a} / {b} / {c}"
    return True, f"seed={a} 对 deployment / slo / search 的变化不变"


@case("request_stream_identical_across_strategies")
def _request_stream_identical(ctx: dict[str, Any]) -> tuple[bool, str]:
    """不同策略看到的请求流**逐位相同**（不只是种子相同）。

    ⚠️ 指纹长度必须与 `workload.summarize` 用的一致（默认 12 位）。
    第一次写这条用例时用了 16 位，于是「88b123367e58」与
    「88b123367e58d43d」被判为不同 —— **一个纯粹的用例 bug**，
    但它看起来像真故障（指纹确实不一样），排查会从错误的方向开始。
    """
    cfg = ctx["cfg"]
    reqs = workload.generate(cfg)
    d1 = emit.fingerprint([r.to_dict() for r in reqs])
    d2 = emit.fingerprint([r.to_dict() for r in workload.generate(cfg)])
    if d1 != d2:
        return False, f"同一配置两次生成请求流不同：{d1} vs {d2}"
    stored = ctx["workload_summary"]["fingerprint"]
    if d1 != stored:
        return False, f"pipeline 记录的指纹 {stored} ≠ 现算 {d1}"
    # ⚠️ 结构检查比「跑两次看看一不一样」更硬：如果哪天有人给
    # `generate` / `workload_seed` 加了一个 `strategy` 参数，
    # 上面那些「跑两次」的检查**仍然会全绿**（默认值一样），
    # 而可比性已经在不知不觉中没了。所以这里直接盯签名。
    import inspect

    for fn in (workload.generate, workload.workload_seed):
        params = list(inspect.signature(fn).parameters)
        extra = [p for p in params if p not in ("cfg",)]
        if extra:
            return False, (f"{fn.__name__} 多了参数 {extra} —— "
                           "请求流一旦能读策略参数，可比性就没了")
    return True, (f"{len(reqs)} 条请求，指纹 {d1}；"
                  f"generate/workload_seed 的签名只接受 cfg")


# --------------------------------------------------------------------------
# 2. 模拟：确定性 **且** 对策略敏感
# --------------------------------------------------------------------------


@case("simulation_deterministic")
def _simulation_deterministic(ctx: dict[str, Any]) -> tuple[bool, str]:
    """同一 `(策略, 请求流)` 两次模拟必须给出同一个 trace 摘要。"""
    cfg = ctx["cfg"]
    reqs = ctx["reqs"]
    s = ctx["probe_strategy"]
    t1 = simulate.simulate(s, reqs, ctx["hw"], ctx["ms"], ctx["dv"], cfg)
    t2 = simulate.simulate(s, reqs, ctx["hw"], ctx["ms"], ctx["dv"], cfg)
    d1 = _trace_digest(t1)
    d2 = _trace_digest(t2)
    if d1 != d2:
        return False, f"两次模拟摘要不同：{d1} vs {d2}"
    return True, f"摘要 {d1}"


@case("simulation_strategy_sensitive")
def _simulation_strategy_sensitive(ctx: dict[str, Any]) -> tuple[bool, str]:
    """**反恒真用例**：不同策略必须给出不同 trace。

    少了这条，`simulation_deterministic` 会被一个「忽略策略、
    永远返回同一个 trace」的实现满足 —— 那种实现是确定性的，
    但它是**坏的**：整个项目的结论都会变成噪声。
    """
    cfg = ctx["cfg"]
    reqs = ctx["reqs"]
    a = Strategy(4, True, 0, 4, "fifo", 100000.0, 256, 0, "none", "always")
    b = Strategy(32, True, 256, 32, "fifo", 100000.0, 1536, 4, "small", "always")
    da = _trace_digest(simulate.simulate(a, reqs, ctx["hw"], ctx["ms"],
                                         ctx["dv"], cfg))
    db = _trace_digest(simulate.simulate(b, reqs, ctx["hw"], ctx["ms"],
                                         ctx["dv"], cfg))
    if da == db:
        return False, f"两条差别很大的策略给出了同一个 trace 摘要 {da}"
    return True, f"{da} ≠ {db}"


def _trace_digest(trace: Any) -> str:
    """trace 的内容摘要 —— 只用**语义**字段，不用对象 repr。"""
    return emit.fingerprint({
        "sid": trace.sid,
        "n_steps": len(trace.steps),
        "makespan_us": round(trace.makespan_s * 1e6),
        "kv_peak": trace.kv_peak_tokens,
        "vram_peak": round(trace.vram_peak_bytes),
        "blocked": trace.n_admission_blocked,
        "stalled": trace.n_decode_stalled,
        "overflow": trace.n_overflow,
        "outcomes": [[o.rid, o.output_tokens, o.rejected,
                      None if o.finish_s is None else round(o.finish_s * 1e6)]
                     for o in trace.outcomes],
    }, 16)


# --------------------------------------------------------------------------
# 3. 约束阶梯：单调 **且** 真的在变
# --------------------------------------------------------------------------


@case("constraint_ladder_monotone_and_alive")
def _ladder(ctx: dict[str, Any]) -> tuple[bool, str]:
    """放松约束 ⇒ 可行点数不减；且至少有一档真的变了。"""
    cfg = ctx["cfg"]
    lad = constraints.ladder(ctx["trials"], cfg)
    for axis in ("latency_axis", "vram_axis"):
        ns = [r["n_feasible"] for r in lad[axis]]
        if any(ns[i + 1] < ns[i] for i in range(len(ns) - 1)):
            return False, f"{axis} 非单调：{ns}"
    lat_ns = [r["n_feasible"] for r in lad["latency_axis"]]
    vram_ns = [r["n_feasible"] for r in lad["vram_axis"]]
    # 反恒真：一条永远返回同样可行集的 _reassess 也是单调的。
    if lat_ns[-1] == lat_ns[0] and vram_ns[-1] == vram_ns[0]:
        return False, (f"两条阶梯都是平的（latency {lat_ns}, vram {vram_ns}）"
                       "—— 单调性被满足，但没有任何约束真的绑住")
    return True, (f"latency {lat_ns[0]}→{lat_ns[-1]}, "
                  f"vram {vram_ns[0]}→{vram_ns[-1]}")


# --------------------------------------------------------------------------
# 4. 分位数：口径可核对
# --------------------------------------------------------------------------


@case("nearest_rank_matches_definition")
def _nearest_rank(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`nearest_rank` 必须等于 `sorted[ceil(q·n)-1]`，空样本返回 NaN。"""
    xs = [3.0, 1.0, 4.0, 1.5, 5.0, 9.0, 2.0, 6.0, 5.5, 3.5]
    srt = sorted(xs)
    for q in (0.01, 0.5, 0.9, 0.99, 1.0):
        want = srt[min(len(srt) - 1, max(0, math.ceil(q * len(srt)) - 1))]
        got = nearest_rank(xs, q)
        if got != want:
            return False, f"q={q}: got {got}, want {want}"
    if not math.isnan(nearest_rank([], 0.99)):
        return False, "空样本应返回 NaN"
    return True, "5 个分位点全部等于定义式；空样本返回 NaN"


@case("metrics_and_controller_quantile_agree")
def _quantile_agree(ctx: dict[str, Any]) -> tuple[bool, str]:
    """控制器看到的分位数与报告口径必须一致。

    两处各写一份实现是本项目的既有设计（控制器不能依赖完整 `Metrics`），
    代价就是「两处会分叉」。这条用例把它变成一条会红的判据。
    """
    from .adaptive import _pct
    xs = [float(i) for i in range(1, 201)]
    for q in (0.5, 0.9, 0.95, 0.99):
        a = nearest_rank(xs, q)
        b = _pct(xs, q)
        if a != b:
            return False, f"q={q}: metrics={a}, adaptive={b}"
    return True, "4 个分位点在两处实现上相等"


# --------------------------------------------------------------------------
# 5. Pareto 代数性质
# --------------------------------------------------------------------------


@case("pareto_algebraic_properties")
def _pareto_props(ctx: dict[str, Any]) -> tuple[bool, str]:
    """支配的自反性、超体积的单调性、退化轴不产生 NaN。"""
    p = (3.0, -2.0, -5.0)
    if pareto.dominates(p, p):
        return False, "一个点支配了自己"
    pts = [(1.0, -3.0, -9.0), (2.0, -2.0, -8.0), (3.0, -1.0, -7.0)]
    ref = [0.0, -10.0, -10.0]
    hv1 = pareto.hypervolume(pts, ref)
    # 加一个被支配点：超体积**不应变化**
    dom = (0.5, -4.0, -9.5)
    if not pareto.dominates(pts[0], dom):
        return False, f"{pts[0]} 应支配 {dom}"
    hv2 = pareto.hypervolume(pts + [dom], ref)
    if abs(hv1 - hv2) > 1e-9:
        return False, f"加被支配点后超体积变了：{hv1} → {hv2}"
    # 退化第三轴：所有 z 相同 ⇒ 3D 超体积 = 2D 超体积 × 板厚
    # ⚠️ 这里第一次写成了「3D 应等于 2D」—— **用例本身错了**。
    # 参考点在第 3 轴上是 `ref[2]`，z 与它之间那一段是有厚度的，
    # 所以 3D 必然比 2D 大一个 `z - ref[2]` 的因子。
    # 一个写错的判据会指向错误的方向排查，而且它看起来像真故障。
    flat = [(1.0, -3.0, -5.0), (2.0, -2.0, -5.0), (3.0, -1.0, -5.0)]
    hv3 = pareto.hypervolume(flat, ref)
    hv2d = pareto.hypervolume_2d([(1.0, -3.0), (2.0, -2.0), (3.0, -1.0)],
                                 (ref[0], ref[1]))
    want = (flat[0][2] - ref[2]) * hv2d
    if abs(hv3 - want) > 1e-9:
        return False, (f"退化 3D 超体积 {hv3} ≠ (z-ref_z)×2D = {want}")
    if not math.isfinite(hv1):
        return False, f"超体积不是有限值：{hv1}"
    return True, (f"hv={hv1:.4f}；加被支配点不变；"
                  f"退化轴 = 板厚×2D（{hv3:.1f} = {flat[0][2]-ref[2]:.1f}×{hv2d:.1f}）")


@case("normalize_zero_span_no_nan")
def _normalize(ctx: dict[str, Any]) -> tuple[bool, str]:
    """某个目标轴全同（跨度 0）时，归一化**不能**产生 NaN。

    这是本项目真实会遇到的：如果所有可行点的吞吐都等于到达率，
    吞吐轴跨度就是 0。若归一化写成 `(x-lo)/(hi-lo)`，那一轴全变 NaN，
    而 NaN 的比较恒为 False ⇒ **所有点都变成互不支配** ⇒
    前沿上会冒出几十个点，看起来「前沿很丰富」。
    """
    pts = [(5.0, -1.0), (5.0, -2.0), (5.0, -3.0)]
    lo, hi = objective.ideal_point(pts), objective.nadir_point(pts)
    norm, _lo, _hi = objective.normalize(pts, lo, hi)
    for row in norm:
        for v in row:
            if not math.isfinite(v):
                return False, f"归一化出现非有限值：{norm}"
    return True, f"跨度 0 的轴归一化后为 {[round(r[0], 3) for r in norm]}"


# --------------------------------------------------------------------------
# 6. 记账：预算、来源、唯一性
# --------------------------------------------------------------------------


@case("search_budget_not_exceeded")
def _budget(ctx: dict[str, Any]) -> tuple[bool, str]:
    """每个搜索器的评估次数不得超过预算。"""
    budget = int(ctx["cfg"]["search"]["budget"])
    bad = [r["searcher"] for r in ctx["search_rows"]
           if int(r["n_evaluated"]) > budget]
    if bad:
        return False, f"超预算的搜索器：{bad}（预算 {budget}）"
    return True, f"{len(ctx['search_rows'])} 个搜索器都 ≤ {budget}"


@case("trials_sid_unique_and_sources_known")
def _unique(ctx: dict[str, Any]) -> tuple[bool, str]:
    """全局 sid 唯一；来源都在已知集合里。"""
    trials = ctx["trials"]
    sids = [t.strategy.sid for t in trials]
    if len(set(sids)) != len(sids):
        dup = len(sids) - len(set(sids))
        return False, f"全局有 {dup} 条重复 sid"
    unacc = acceptance.count_unaccounted(trials)
    if unacc:
        return False, f"{unacc} 条试验的来源不在 {acceptance.KNOWN_SOURCES}"
    return True, f"{len(sids)} 条试验，sid 全唯一，来源全部已知"


@case("outcomes_accounted_for_every_request")
def _outcomes(ctx: dict[str, Any]) -> tuple[bool, str]:
    """每条请求恰好有一个结局；完成 + 拒绝 = 总数。"""
    trace = simulate.simulate(ctx["probe_strategy"], ctx["reqs"], ctx["hw"],
                              ctx["ms"], ctx["dv"], ctx["cfg"])
    n = len(ctx["reqs"])
    rids = [o.rid for o in trace.outcomes]
    if len(rids) != n:
        return False, f"结局数 {len(rids)} ≠ 请求数 {n}"
    if len(set(rids)) != n:
        return False, "有请求出现了两个结局"
    done = sum(1 for o in trace.outcomes if not o.rejected)
    rej = sum(1 for o in trace.outcomes if o.rejected)
    if done + rej != n:
        return False, f"完成 {done} + 拒绝 {rej} ≠ {n}"
    return True, f"{n} 条请求：完成 {done}，拒绝 {rej}"


# --------------------------------------------------------------------------
# 7. 保险丝：**真的会响**
# --------------------------------------------------------------------------


@case("step_fuse_fires_when_tripped")
def _step_fuse(ctx: dict[str, Any]) -> tuple[bool, str]:
    """把步数上限压到 0，模拟必须**抛异常**而不是静默跑满。

    一条从不触发的保险丝与没有保险丝无法区分。所以这里主动把它踩响。
    """
    original = simulate.MAX_STEPS_PER_REQ
    try:
        simulate.MAX_STEPS_PER_REQ = 0
        try:
            simulate.simulate(ctx["probe_strategy"], ctx["reqs"], ctx["hw"],
                              ctx["ms"], ctx["dv"], ctx["cfg"])
        except RuntimeError as exc:
            return True, f"按预期抛 RuntimeError：{str(exc).splitlines()[0][:60]}"
        return False, "步数上限压到 0 后模拟仍正常结束 —— 保险丝是死的"
    finally:
        simulate.MAX_STEPS_PER_REQ = original


@case("kv_stall_fuse_reading_recorded")
def _kv_stall(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`n_decode_stalled` 是一个**读数**，必须出现在产物里。

    它正常恒为 0 —— 但「恒为 0」本身要算出来并记下来，
    否则「KV 背压没发生」这句话没有证据。
    """
    trace = simulate.simulate(ctx["probe_strategy"], ctx["reqs"], ctx["hw"],
                              ctx["ms"], ctx["dv"], ctx["cfg"])
    m = metrics_mod.compute(trace, ctx["probe_strategy"], ctx["hw"],
                            ctx["dv"], ctx["cfg"], ctx["reqs"])
    if not hasattr(m, "n_decode_stalled"):
        return False, "Metrics 里没有 n_decode_stalled"
    if m.n_decode_stalled < 0:
        return False, f"计数为负：{m.n_decode_stalled}"
    return True, (f"n_decode_stalled={m.n_decode_stalled} "
                  f"n_overflow={m.n_overflow} n_kv_blocked={m.n_kv_blocked}")


# --------------------------------------------------------------------------
# 8. 产物本身：合法 JSON、无 NaN、数字可追溯
# --------------------------------------------------------------------------

def _reject_json_constant(tok: str) -> Any:
    """`json.loads` 的 `parse_constant` 钩子：遇到裸 `NaN` / `Infinity` 就抛。

    ⚠️ 这里为什么**不用正则**：第一版是用 `re.search(r"NaN")` 扫原始文本，
    结果在 `invariants.json` 上误报 —— 那份文件里有一句中文说明
    提到了 `NaN` 这个词，正则分不清「JSON 字面量 `NaN`」和
    「字符串里的一串字符」。误报的代价不只是噪音：它逼着人把这条判据
    调松或者干脆跳过，而一旦调松，真正的裸 NaN 也就溜过去了。

    换成 `parse_constant` 之后，判定由 **JSON 解析器自己的词法器**做 ——
    它天然知道「引号外面才是字面量」。这不是放松，是把启发式换成精确判定。
    """
    raise ValueError(f"裸 JSON 常量 {tok!r}（合法 JSON 不允许）")


@case("artifacts_are_strict_json")
def _strict_json(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`out/` 下每个 JSON 都必须是**严格** JSON（不许裸 NaN / Infinity）。

    两层判定，缺一不可：
    1. `parse_constant` —— 裸 `NaN` / `Infinity` 在**解析阶段**就被拒；
    2. `json.dumps(allow_nan=False)` —— 解析成功了但值是 `nan`/`inf`
       （例如从 Python 对象直接写出去）也拒。

    第 2 层不是冗余的：`json.loads` 默认会把 `NaN` 解析成 `float("nan")`，
    所以一份 `{"x": NaN}` 若绕过第 1 层，会在这里被抓住。
    """
    import json
    from pathlib import Path

    root = emit.resolve(ctx["cfg"]["paths"]["out_dir"])
    bad: list[str] = []
    n = 0
    for p in sorted(root.rglob("*.json")):
        n += 1
        raw = p.read_text(encoding="utf-8")
        try:
            obj = json.loads(raw, parse_constant=_reject_json_constant)
            json.dumps(obj, allow_nan=False)
        except (ValueError, TypeError) as exc:
            bad.append(f"{p.name}: {exc}")
    if bad:
        return False, "; ".join(bad)
    return True, f"{n} 个 JSON 全部是严格 JSON"


@case("report_claims_match_artifacts")
def _claims(ctx: dict[str, Any]) -> tuple[bool, str]:
    """报告里引用的每个数字都必须与 `out/` 里的对应文件一致。

    ⚠️ 这条防的是「报告里的谎话」—— 报告是唯一**无法从内部**发现
    自己错了的产物。数字一旦硬编码，改一次配置它就变成谎话，
    而读者看不出任何异常。所以 `report.py` 必须把引用过的数字
    登记到 `out/report_claims.json`，这里逐个回到源文件核对。
    """
    claims = emit.read_json("out/report_claims.json")
    src = emit.read_json("out/report_sources.json")
    bad: list[str] = []
    for c in claims["claims"]:
        path, key = c["source"], c["key"]
        if path not in src:
            bad.append(f"{c['name']}: 源 {path} 未登记")
            continue
        got = _dig(src[path], key)
        if got is None:
            bad.append(f"{c['name']}: 在 {path} 里找不到 {key}")
            continue
        if isinstance(c["value"], float) or isinstance(got, float):
            if not math.isclose(float(c["value"]), float(got),
                                rel_tol=1e-9, abs_tol=1e-9):
                bad.append(f"{c['name']}: 报告 {c['value']} ≠ 源 {got}")
        elif c["value"] != got:
            bad.append(f"{c['name']}: 报告 {c['value']!r} ≠ 源 {got!r}")
    if bad:
        return False, "; ".join(bad[:4])
    return True, f"{len(claims['claims'])} 条引用全部与源文件一致"


def _dig(obj: Any, key: str) -> Any:
    """按 `a.b.c` 取嵌套值；列表用 `a.0.b`。"""
    cur = obj
    for part in key.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
        else:
            return None
    return cur


# --------------------------------------------------------------------------
# 9. 元用例：门槛与用例自己都得会红
# --------------------------------------------------------------------------


@case("acceptance_thresholds_can_fail")
def _thresholds_can_fail(ctx: dict[str, Any]) -> tuple[bool, str]:
    """把每个门槛的阈值设成不可能满足的值，它必须变红。

    一个永远不会失败的门槛，与没有门槛在产物里长得一样。
    """
    base = acceptance.evaluate(ctx["acceptance_ctx"])
    alive: list[str] = []
    dead: list[str] = []
    for key, impossible in (
        ("min_frontier_points", 10 ** 9), ("min_feasible", 10 ** 9),
        ("min_search_gain_vs_random", 10 ** 9),
        ("max_duplicate_trials", -1), ("min_adaptive_comparisons", 10 ** 9),
        ("max_adaptive_regret_pct", -10 ** 9),
        ("min_controller_probes", 10 ** 9), ("max_unaccounted_trials", -1),
        ("min_sid_unique", 10 ** 9),
    ):
        cctx = _with_threshold(ctx["acceptance_ctx"], key, impossible)
        out = acceptance.evaluate(cctx)
        hit = [c for c in out["checks"] if c["name"] == key]
        if hit and not hit[0]["passed"]:
            alive.append(key)
        else:
            dead.append(key)
    if dead:
        return False, f"这些门槛在不可能满足的阈值下仍然通过（= 装饰品）：{dead}"
    return True, f"{len(alive)}/{len(base['checks'])} 个门槛都被证实会红"


def _with_threshold(ctx: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    import copy
    out = copy.deepcopy(ctx)
    out["cfg"]["acceptance"][key] = value
    return out


@case("sid_format_distinguishes_bool_from_int")
def _fmt_axis(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`True` 与 `1` 在 id 里必须不同。

    Python 里 `isinstance(True, int)` 为真，格式化时若先判 `int`，
    `continuous=True` 会变成 `1` —— 与任何取值恰好为 `1` 的维度撞形。
    这个 bug 只在拼 id 时暴露，值本身完全正常。

    ⚠️ 这条用例**第一版写错了**：它比较的是 `continuous=True` 与
    `continuous=False` 两条策略的 sid，而它们即使都退化成 `1` / `0`
    也仍然不同 —— 于是这条用例**恒绿**，什么都没防住。
    正确的判据是直接盯 `_fmt_axis(True) != _fmt_axis(1)`。
    「用例能不能红」这件事必须自检，就是为了抓这种错。
    """
    from .schema import _fmt_axis as fmt
    for b, i in ((True, 1), (False, 0)):
        if fmt(b) == fmt(i):
            return False, (f"_fmt_axis({b}) == _fmt_axis({i}) == {fmt(b)!r}"
                           " —— 语义不同的两个维度在 id 里撞形")
    sid = Strategy(4, True, 0, 4, "fifo", 1.0, 4, 0, "none", "always").sid
    field = sid.split("|")[1]
    if field not in ("T", "F"):
        return False, f"continuous 那一格是 {field!r}，不是 T/F"
    return True, (f"_fmt_axis(True)={fmt(True)!r} vs _fmt_axis(1)={fmt(1)!r}；"
                  f"continuous 格 = {field!r}")


@case("strategy_space_stats_are_computed")
def _space_stats(ctx: dict[str, Any]) -> tuple[bool, str]:
    """空间统计必须与**实际枚举**一致，不许硬编码。"""
    stats = strat.space_stats()
    n_raw = 1
    for values in AXIS_DOMAIN.values():
        n_raw *= len(values)
    if int(stats["raw_space"]) != n_raw:
        return False, f"raw_space {stats['raw_space']} ≠ 维度乘积 {n_raw}"
    #: ⚠️ 一次全枚举同时统计总数与合法数。原先分别跑 `iter_valid()` 与
    #: `iter_all()`，等于把同一份 64.5 万组合的空间**枚举了两遍**；
    #: 判据本身（统计值必须等于实际枚举结果）不因此改变。
    n_all = 0
    n_valid = 0
    for s in strat.iter_all():
        n_all += 1
        if not strat.structure_violations(s):
            n_valid += 1
    if int(stats["valid_space"]) != n_valid:
        return False, f"valid_space {stats['valid_space']} ≠ 实际枚举 {n_valid}"
    if n_all != n_raw:
        return False, f"iter_all 产出 {n_all} ≠ {n_raw}"
    return True, (f"raw {n_raw} / valid {n_valid} / "
                  f"剪枝 {stats['prune_frac']:.3f}")


#: 只读子命令 → 实现函数名。
#: ⚠️ `searchers` 是 `compare` 的**别名**（同一个 `cmd_compare`），
#: 所以这里不能简单地 `f"cmd_{name}"` —— 第一版就是这么写的，
#: 于是用例报 `searchers(缺 cmd_searchers)`，**是这条用例自己抓到了
#: 这个错**。这正好说明它不只是防崩溃，也在核对「命令表与实际实现对得上」。
#: 与 `cli.build_parser()` 对表，见下面的用例。
READONLY_CMDS: tuple[tuple[str, str], ...] = (
    ("explain", "cmd_explain"),
    ("frontier", "cmd_frontier"),
    ("compare", "cmd_compare"),
    ("searchers", "cmd_compare"),
    ("ladder", "cmd_ladder"),
    ("adaptive", "cmd_adaptive"),
    ("dag", "cmd_dag"),
    ("list", "cmd_list"),
    ("check", "cmd_check"),
)


@case("readonly_subcommands_all_run")
def _cli_smoke(ctx: dict[str, Any]) -> tuple[bool, str]:
    """全部**只读**子命令必须跑得完、且返回 0。

    ⚠️ 这条用例是**事后补的**，起因是一次真实翻车：`main.py ladder`
    带着 `KeyError: 'P99'`（`label.replace('axis','binding')` 里的 label
    是 `"P99"` / `"显存"`，根本不含 `axis`，于是去查 `doc["P99"]`）
    一路活到了交付前。门槛和对抗用例当时都在核对**数字**，
    没有一条在核对「只读入口本身还能不能跑」——
    而崩溃不是「读数不对」，是「读不到数」。这两种失败在产物里
    长得一模一样：都没有产物。

    这里刻意用 `getattr(cli, fn_name)` 在**调用时**取函数，
    而不是复用 parser 里绑好的 `fn` —— 因为 `argparse` 的
    `set_defaults(fn=...)` 在**建 parser 时就绑死了函数对象**，
    之后 patch 模块属性对它无效。用 getattr 才让元用例能构造反例。

    同时与 parser 的子命令集合对表：将来加了新子命令而忘了登记，
    这条用例会自己红，不需要谁记得回来改。
    """
    import argparse as _argparse
    import io
    from contextlib import redirect_stdout

    from . import cli as cli_mod

    declared: set[str] = set()
    for act in cli_mod.build_parser()._actions:
        if getattr(act, "choices", None):
            declared |= set(act.choices)
    expected = {n for n, _ in READONLY_CMDS} | {"run"}
    if declared != expected:
        return False, (f"子命令集合变了：parser={sorted(declared)}，"
                       f"用例登记={sorted(expected)} —— 请同步 READONLY_CMDS")

    bad: list[str] = []
    for name, fn_name in READONLY_CMDS:
        fn = getattr(cli_mod, fn_name, None)
        if fn is None:
            bad.append(f"{name}(缺 {fn_name})")
            continue
        try:
            with redirect_stdout(io.StringIO()):
                rc = fn(_argparse.Namespace())
        except SystemExit as exc:
            if exc.code not in (0, None):
                bad.append(f"{name}(SystemExit {exc.code})")
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{name}({type(exc).__name__}: {exc})")
        else:
            if int(rc or 0) != 0:
                bad.append(f"{name}(exit={rc})")
    if bad:
        return False, "只读子命令失败：" + "；".join(bad)
    return True, f"{len(READONLY_CMDS)} 个只读子命令全部返回 0"


@case("subcommand_help_declares_readwrite")
def _cli_help_markers(ctx: dict[str, Any]) -> tuple[bool, str]:
    """每个子命令的 `--help` 必须**恰好**声明一个读写标记（`会写盘` / `只读`），
    且声明「只读」的那批必须与 `READONLY_CMDS` 逐字对上。

    ⚠️ 为什么值得一条用例：README 的 A.3 契约表由
    `diagnostics/check_readme.py` 对着每个子命令的 `--help` **逐条机器核**，
    判据就是这两个标记。但那条核对在**项目外**（诊断脚本，不进 `run`），
    于是「`--help` 里的标记丢了」这件事在流水线里看不见 ——
    更糟的是它**核不出来**：check_readme 是拿 `--help` 去核 README 的，
    两边一起丢标记就等于两边一起漂移，核对会报「一致」。
    所以要在流水线里钉一条：标记必须在，且只读集合与 `READONLY_CMDS` 一致。

    这里读的是 `subparser.description`（也就是 `--help` 真正印出来的那段），
    不是 `help=` —— `help=` 只印在**父级**的 `--help` 里。
    """
    from . import cli as cli_mod

    sub = None
    for act in cli_mod.build_parser()._actions:
        if getattr(act, "choices", None):
            sub = act
            break
    if sub is None:
        return False, "parser 里找不到子命令集合"

    write_mark, read_mark = "会写盘", "只读"
    declared_readonly: set[str] = set()
    bad: list[str] = []
    for name, sp in sub.choices.items():
        desc = sp.description or ""
        n_write = desc.count(write_mark)
        n_read = desc.count(read_mark)
        if (n_write > 0) == (n_read > 0):
            bad.append(f"{name}(会写盘 {n_write} / 只读 {n_read})")
            continue
        if n_read:
            declared_readonly.add(name)
        elif name != "run":
            bad.append(f"{name}(标了「会写盘」却不是 run)")
    if bad:
        return False, ("子命令的读写标记不合规（每个必须**恰好一个**）："
                       + "；".join(bad))
    expected = {n for n, _ in READONLY_CMDS}
    if declared_readonly != expected:
        return False, (f"`--help` 声明的只读集合 {sorted(declared_readonly)} "
                       f"与 READONLY_CMDS {sorted(expected)} 不一致")
    return True, (f"{len(sub.choices)} 个子命令各有一个读写标记；"
                  f"其中只读 {len(declared_readonly)} 个与 READONLY_CMDS 一致")


@case("check_reevaluates_under_current_thresholds")
def _check_is_live(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`check` 必须按**当前**阈值重判，不许回放产物里的旧标志。

    ⚠️ 为什么值得一条用例：`check` 的卖点是「改完阈值立刻重检」——
    这是它**不重跑模拟**的前提。但如果它顺手读 `out/trials.json` 里
    存好的 `feasible` 字段，那么在**更严**的 SLO 下它照样报「9/9 全过」：
    一个看起来在工作、实际上在回答上一个问题的入口。
    这类错在产物里看不出来 —— 它每次都有输出，而且输出得很像真的。

    判据是**两次运行必须不同**：同一个 `out/`，SLO 松（4500 ms）
    必须全过，SLO 紧（800 ms）必须红。两者相同就说明阈值没进去。

    实测读数：4500→182 可行 / 20 前沿；2600→99 / 14；1200→0 / 0
    且门槛 7/9。所以这条判据有真实的中间状态可看，不是二值跳变。
    """
    import copy
    import io
    from contextlib import redirect_stdout

    from . import cli as cli_mod

    base = config.load_config()

    def run_at(p99: float) -> str:
        cfg = copy.deepcopy(base)
        cfg["slo"]["p99_e2e_ms_max"] = p99
        with _patched(config, "load_config", lambda *a, **k: cfg):
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_mod.cmd_check(None)
        return buf.getvalue()

    loose = run_at(4500.0)
    tight = run_at(800.0)
    if loose == tight:
        return False, ("两种 SLO 下 `check` 输出完全相同 —— 它没有用当前阈值"
                       "重判（多半在读产物里存好的 feasible 标志）")
    if "门槛 9/9" not in loose:
        return False, f"宽阈值下应当全过，实际是：{loose.splitlines()[0]}"
    if "门槛 9/9" in tight:
        return False, "SLO 收到 800 ms 后仍报全过 —— 判据没跟着阈值动"
    return True, (f"宽阈值 {loose.splitlines()[0]} / "
                  f"严阈值 {tight.splitlines()[0]}（阈值真的进去了）")


#: `lineage.json:extra` 里**允许**出现的键。#: 前两个是 provenance 事实；`sim_seconds` 是**墙钟读数** ——
#: 它天然不满足「同输入 ⇒ 同字节」，见下面的用例。
LINEAGE_EXTRA_ALLOWED = frozenset(
    {"n_simulations", "pruned_stale_files", "sim_seconds"})

#: 其中**唯一**不参与可复现性的那个。
LINEAGE_EXTRA_VOLATILE = frozenset({"sim_seconds"})


@case("lineage_extra_fields_declared")
def _lineage_extra(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`lineage.json` 是**来源记录**，它的 `extra` 键必须与声明一致。

    ⚠️ 为什么值得一条用例：来源记录的隐含契约是「同 seed + 同配置 +
    同代码 ⇒ 同字节」，而**墙钟读数天生违反它**。实测两次 `run`：
    22 个产物里只有 `lineage.json` 与 `report_sources.json` 不同，
    而差异**只**来自 `extra.sim_seconds`（后者那处是它的镜像）。

    这条用例把 `extra` 的键冻住。将来谁往来源记录里塞一个时间戳 /
    耗时 / 主机名 / PID，它必须同时来改 README 里那句可复现性声明 ——
    否则「同 seed 逐位可复现」就悄悄变成一句谎话。而这类谎话在产物里
    **看不出来**：每次跑都有输出，输出得还挺像真的。

    注意它**不是**在说 `sim_seconds` 不该存在 —— 那个读数是好的，
    只是必须被**声明**为易变，不能混在 provenance 里冒充稳定量。
    """
    doc = ctx.get("lineage")
    if doc is None:
        # 局部 import：`pipeline` 在模块层反过来 import 本模块，
        # 放顶层会成环。`run` 里总是把 `lineage` 放进 ctx，
        # 这条分支只是为了让本用例能单独跑。
        from . import pipeline as _pl
        doc = emit.read_json(_pl.ARTIFACTS["lineage"])
    extra = doc.get("extra", {})
    keys = set(extra)
    undeclared = sorted(keys - LINEAGE_EXTRA_ALLOWED)
    if undeclared:
        return False, (f"lineage.extra 出现未声明的键 {undeclared} —— "
                       f"若它是时间/耗时/主机相关，"
                       f"「同 seed 逐位可复现」这句话就不再成立，"
                       f"必须更新 README 的可复现性声明")
    missing = sorted(LINEAGE_EXTRA_ALLOWED - keys)
    if missing:
        return False, (f"lineage.extra 缺了已声明的键 {missing} —— "
                       f"声明烂掉了，请同步 LINEAGE_EXTRA_ALLOWED")
    return True, (f"extra 键 = {sorted(keys)}；"
                  f"其中易变（不参与可复现）的只有 "
                  f"{sorted(LINEAGE_EXTRA_VOLATILE)}")


@case("scratch_files_are_pruned")
def _prune_scratch(ctx: dict[str, Any]) -> tuple[bool, str]:
    """`out/` 里下划线前缀的**临时文件**必须被清掉，产物不许被误删。

    ⚠️ 这条是被一次真翻车逼出来的：自检要往 `out/` 里写一个
    「必须让它红」的坏 JSON 探针（`_selftest_nan.json`），
    它由 `finally` 清理 —— 但如果进程在写完探针之后被打断，
    它就会**留到下一次运行**。而下一次运行的 `artifacts_are_strict_json`
    在 `run_all` 里跑，**先于** `self_test`，于是它会看到这个残留并变红。

    也就是说：**一次运行会因为上一次的测试残留而红。**
    一个真读数被一个假原因触发，比不报还糟 —— 它会逼着人去忽略那条判据。

    判据两条：
    1. 临时文件（`_` 前缀）必须被删掉；
    2. `prune` **不许删掉任何非临时文件** —— `out/` 不在版本控制里
       （本项目除 `README.md` 外都还没 `git add`），误删没有兜底。
    """
    rel = ctx["cfg"]["paths"]["out_dir"]
    out_dir = emit.resolve(rel)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = out_dir / "_prune_probe.json"
    probe.write_text('{"x": NaN}', encoding="utf-8")
    try:
        removed = emit.prune_out_dir(rel, emit.OUT_SUFFIXES)
        if probe.exists():
            return False, ("下划线前缀的临时文件没被清掉 —— 上次运行被中断时"
                           "留下的自检探针会污染下一次运行")
        stray = [r for r in removed
                 if not str(r).split("/")[-1].split("\\")[-1].startswith("_")]
        if stray:
            return False, (f"prune 删掉了非临时文件 {stray} —— "
                           f"这个工作区没有版本控制兜底，不许误删")
    finally:
        probe.unlink(missing_ok=True)
    return True, (f"临时文件被清掉（本次清掉 {len(removed)} 个，"
                  f"其中非临时的 0 个）")


#: E2 的两种口径各自的键名：`(同吞吐点, 组内最小)`。
_DUAL_METRIC_KEYS = {
    "E2": (("spec_p99_ms", "spec_min_p99_ms"),
           ("nospec_p99_ms", "nospec_min_p99_ms")),
}


@case("expectations_report_both_metric_views")
def _exp_dual_metric(ctx: dict[str, Any]) -> tuple[bool, str]:
    """期望表里的读数必须**与它自己声明的口径一致**。

    这条用例由两个**口径 bug** 逼出来 —— 两个都不是算错，是**说错了**：

    1. **E2**：声明写的是「各自的最低 P99」，而代码选的是
       「**最高吞吐点**」—— 判据与声明指的不是同一个对象。
       修法是两个口径都报，并注明两者同向还是反向。
    2. **E3**：声明问的是「分块**是否**降低尾部延迟」—— 一个**因果**
       问题；而实现比的是「两组各自的最优点」，两组在其余 9 维上也不同。
       实测：182 个可行点里，`chunk=0` 与 `chunk>0` 在其余 9 维上配成对的
       组数是 **0** —— 产物里根本不存在受控对照。混淆比较回答的是
       「两组各自能调到多好」，不是「chunk 的效应」。
       修法是流水线里显式做一次**受控 A/B**（`pipeline._chunk_ablation`）。

    这条用例不查数字对不对，只查读数**自洽**：

    - E2：两种口径的键都在；`组内最小 ≤ 该点的值`（数学必然）；
      结论相反时 `detail` 里必须有「反向」字样 —— 相反的真读数不许静默印出。
    - E3：`full_p99_ms` 等于扫描表里 `chunk=0` 那一格，
      `best_chunk_p99_ms` 等于非 0 档的最小值，且 `best_chunk` 就是那个
      argmin。任何一条对不上，就说明报告的结论与它引用的表**不是同一份数据**。
    """
    from . import expectations as exp_mod

    exp_ctx = ctx.get("expectations_ctx")
    if exp_ctx is None:
        # ⚠️ 不退回「读产物」：那样元用例就构造不出反例了（产物已经写好），
        # 于是这条用例会**永远绿** —— 一条不响的保险丝。
        # `run` 里总会带上这份上下文。
        return False, ("ctx 里没有 `expectations_ctx` —— 本用例必须重新求值，"
                       "读产物会让它无法自检")
    rows = {r["id"]: r for r in exp_mod.evaluate(exp_ctx)["rows"]}
    notes: list[str] = []

    # ---- E2：两种口径 ----
    r2 = rows.get("E2")
    if r2 is None:
        return False, "E2 不在期望表里"
    m = r2.get("measured") or {}
    for at_pt, at_min in _DUAL_METRIC_KEYS["E2"]:
        if at_pt not in m or at_min not in m:
            return False, (f"E2 缺口径键：需要 {at_pt} 与 {at_min} 都在，"
                           f"实际有 {sorted(m)}")
        if m[at_min] is not None and m[at_min] > m[at_pt] + 1e-9:
            return False, (f"E2: {at_min}={m[at_min]:.1f} > {at_pt}="
                           f"{m[at_pt]:.1f} —— 组内最小值不可能大于组内某点，"
                           f"算错了")
    (a_pt, a_min), (b_pt, b_min) = _DUAL_METRIC_KEYS["E2"]
    if m[a_min] is not None and m[b_min] is not None:
        same = (m[a_min] < m[b_min]) == (m[a_pt] < m[b_pt])
        if not same and "反向" not in (r2.get("detail") or ""):
            return False, ("E2 两个口径结论相反，但 detail 里没有「反向」标注 "
                           "—— 相反的真读数不许静默印出")
        notes.append(f"E2:{'同向' if same else '反向'}")

    # ---- E3：受控 A/B 自洽 ----
    r3 = rows.get("E3")
    if r3 is None:
        return False, "E3 不在期望表里"
    m3 = r3.get("measured") or {}
    if m3.get("confounded"):
        # 受控 A/B 跑不了时的退路：至少要**明确标出它是混淆的**。
        if "混淆" not in (r3.get("how") or ""):
            return False, "E3 用了混淆比较，却没在 `how` 里标明它混淆"
        notes.append("E3:退路(已标明混淆)")
    else:
        sweep = m3.get("sweep_p99_ms") or {}
        if not sweep:
            return False, "E3 缺 `sweep_p99_ms` —— 受控 A/B 的原始扫描表不见了"
        if "0" not in sweep:
            return False, "E3 的扫描表里没有 `chunk=0` 那一格"
        if abs(float(m3["full_p99_ms"]) - float(sweep["0"])) > 1e-6:
            return False, (f"E3: full_p99_ms={m3['full_p99_ms']} ≠ "
                           f"扫描表 chunk=0 的 {sweep['0']} —— 结论与它引用的表"
                           f"不是同一份数据")
        chunked = {int(k): float(v) for k, v in sweep.items() if int(k) != 0}
        if not chunked:
            return False, "E3 的扫描表里没有任何分块档"
        argmin = min(chunked, key=lambda k: chunked[k])
        if int(m3["best_chunk"]) != argmin:
            return False, (f"E3: best_chunk={m3['best_chunk']} 不是扫描表的 "
                           f"argmin={argmin}")
        if abs(float(m3["best_chunk_p99_ms"]) - chunked[argmin]) > 1e-6:
            return False, "E3: best_chunk_p99_ms 与扫描表里该档的值不一致"
        notes.append(f"E3:受控A/B(chunk={argmin})")
    return True, "；".join(notes)


# --------------------------------------------------------------------------
# 跑全部 + 自检
# --------------------------------------------------------------------------


def run_all(ctx: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, fn in CASES.items():
        try:
            ok, detail = fn(ctx)
        except Exception as exc:  # noqa: BLE001 —— 用例自己炸了就是红的
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        rows.append({"name": name, "passed": bool(ok), "detail": detail})
    passed = sum(1 for r in rows if r["passed"])
    return {
        "n_cases": len(rows),
        "n_passed": passed,
        "n_failed": len(rows) - passed,
        "all_passed": passed == len(rows),
        "cases": rows,
    }


def self_test(ctx: dict[str, Any]) -> dict[str, Any]:
    """**元用例**：验证每条用例都真的会红。

    做法：对每条用例构造一个「必须让它红」的输入 —— 通常是
    临时把某个函数换成一份**坏实现**，然后看用例是否变红。

    ⚠️ 这一步不是形式主义。一条永远绿的用例与没有用例在产物里
    长得一模一样，而「写了一条永不触发的保险丝」正是本项目
    最容易犯的错。所以「N 条里验证了 M 条」这个**覆盖比例本身**
    要如实报出来 —— 报「全部验证通过」而实际只覆盖了一半，
    就是在制造一条无法从产物内部发现的谎话。
    """
    import copy

    checks: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"case": name, "went_red": not ok,
                       "detail": detail[:110]})

    def record_control(name: str, ok: bool, detail: str) -> None:
        """反向对照：灌一个**合法**输入，用例必须**保持绿**。

        ⚠️ 为什么需要这一类：反例只证明了「判据会红」，证明不了
        「判据只在该红的时候红」。一条对任何输入都红的判据同样没有信息量，
        而且它比恒绿的判据更危险 —— 恒绿只是没防住，恒红会逼着人
        绕过它。`artifacts_are_strict_json` 曾经就是恒红的一半：
        正则把中文说明里的 `NaN` 一词读成了裸常量。
        """
        controls.append({"case": name, "stayed_green": bool(ok),
                         "detail": detail[:110]})

    def run_case(name: str) -> tuple[bool, str]:
        try:
            return CASES[name](ctx)
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"

    # --- 1. 阶梯：把 `_reassess` 换成「永远返回同样可行集」的假实现 ---
    with _patched(constraints, "ladder",
                  lambda trials, cfg: _flat_ladder(constraints.ladder,
                                                   trials, cfg)):
        ok, d = run_case("constraint_ladder_monotone_and_alive")
        record("constraint_ladder_monotone_and_alive", ok, d)

    # --- 2. 确定性：让 simulate 每次返回不同的 trace ---
    original_sim = simulate.simulate
    counter = {"n": 0}

    def jittered(*args: Any, **kw: Any):
        counter["n"] += 1
        tr = original_sim(*args, **kw)
        tr.makespan_s += counter["n"] * 1e-6
        return tr

    with _patched(simulate, "simulate", jittered):
        ok, d = run_case("simulation_deterministic")
        record("simulation_deterministic", ok, d)

    # --- 3. 策略敏感性：让 simulate 忽略策略 ---
    with _patched(simulate, "simulate", _blind_sim(original_sim)):
        ok, d = run_case("simulation_strategy_sensitive")
        record("simulation_strategy_sensitive", ok, d)

    # --- 4. 分位数：把 nearest_rank 换成常量 ---
    with _patched(invariants_self(), "nearest_rank", lambda xs, q: 0.0):
        ok, d = run_case("nearest_rank_matches_definition")
        record("nearest_rank_matches_definition", ok, d)

    # --- 5. 控制器口径：把 _pct 换成插值版 ---
    import serving.adaptive as _adaptive
    with _patched(_adaptive, "_pct", _interpolating_pct()):
        ok, d = run_case("metrics_and_controller_quantile_agree")
        record("metrics_and_controller_quantile_agree", ok, d)

    # --- 6. sid 拼形：让 _fmt_axis 先判 int（于是 True → "1"）---
    import serving.schema as _schema
    with _patched(_schema, "_fmt_axis", _bool_blind_fmt()):
        #: ⚠️ `Strategy.sid` 有缓存。若不清空，坏 `_fmt_axis` 会被
        #: 「这一步之前已经算过同一个 sid」的缓存命中绕过 ——
        #: 元用例会**恒绿**。缓存本身遮蔽了故障，所以必须在注入前清一次。
        _schema._sid_of.cache_clear()
        ok, d = run_case("sid_format_distinguishes_bool_from_int")
        record("sid_format_distinguishes_bool_from_int", ok, d)
    #: 清掉用坏实现算出的毒化条目，避免污染后续用例。
    _schema._sid_of.cache_clear()

    # --- 7. 支配：让 dominates 恒为 False ---
    with _patched(pareto, "dominates", lambda a, b: False):
        ok, d = run_case("pareto_algebraic_properties")
        record("pareto_algebraic_properties", ok, d)

    # --- 8. 归一化：用会除零的版本 ---
    with _patched(objective, "normalize", _naive_normalize()):
        ok, d = run_case("normalize_zero_span_no_nan")
        record("normalize_zero_span_no_nan", ok, d)

    # --- 9. 预算：把某行的评估次数改成超预算 ---
    bad = copy.deepcopy(ctx)
    if bad.get("search_rows"):
        bad["search_rows"] = [dict(r) for r in bad["search_rows"]]
        bad["search_rows"][0]["n_evaluated"] = int(
            ctx["cfg"]["search"]["budget"]) + 1
        ok, d = _run_with(CASES["search_budget_not_exceeded"], bad)
        record("search_budget_not_exceeded", ok, d)

    # --- 10. sid 唯一：塞一条重复试验进去 ---
    bad2 = copy.deepcopy(ctx)
    if bad2.get("trials"):
        bad2["trials"] = list(bad2["trials"]) + [bad2["trials"][0]]
        ok, d = _run_with(CASES["trials_sid_unique_and_sources_known"], bad2)
        record("trials_sid_unique_and_sources_known", ok, d)

    # --- 11. 请求流种子：让它偷偷读 deployment ---
    original_seed = workload.workload_seed

    def seed_reads_deployment(cfg: dict[str, Any]) -> int:
        """坏实现：把 deployment 混进种子。

        ⚠️ 必须让**不同 cfg 给出不同结果**，否则用例仍然会绿。
        用固定偏移（`+1`）是错的：`a`/`b`/`c` 三个种子会一起变，
        等式仍然成立，用例照样绿 —— 那样这条自检本身就是恒真的。
        """
        bump = 1 if str(cfg.get("deployment", {}).get("hardware")) == \
            "a100-40g" else 0
        return original_seed(cfg) ^ bump

    with _patched(workload, "workload_seed", seed_reads_deployment):
        ok, d = run_case("workload_seed_ignores_strategy_and_deployment")
        record("workload_seed_ignores_strategy_and_deployment", ok, d)

    # --- 12. 严格 JSON：正反两面都要验 ---
    out_dir = emit.resolve(ctx["cfg"]["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    bad_probe = out_dir / "_selftest_nan.json"
    good_probe = out_dir / "_selftest_prose.json"
    try:
        # 反面：裸 NaN 必须让它红
        bad_probe.write_text('{"x": NaN}', encoding="utf-8")
        ok, d = run_case("artifacts_are_strict_json")
        record("artifacts_are_strict_json", ok, d)

        # 正面：`NaN` 只作为**字符串内容**出现时必须保持绿。
        # 这一条是那个误报 bug 的回归测试 —— 没有它，
        # 下次有人再把文本正则加回来，产物里看不出任何区别。
        bad_probe.unlink(missing_ok=True)
        good_probe.write_text(
            '{"note": "裸 NaN / Infinity 不是合法 JSON", "n": 1}',
            encoding="utf-8")
        ok, d = run_case("artifacts_are_strict_json")
        record_control("artifacts_are_strict_json", ok, d)
    finally:
        bad_probe.unlink(missing_ok=True)
        good_probe.unlink(missing_ok=True)

    # --- 13. 步数保险丝：让 simulate 把 RuntimeError 吞掉 ---
    def swallow_fuse(*args: Any, **kw: Any):
        try:
            return original_sim(*args, **kw)
        except RuntimeError:
            return _empty_trace()

    with _patched(simulate, "simulate", swallow_fuse):
        ok, d = run_case("step_fuse_fires_when_tripped")
        record("step_fuse_fires_when_tripped", ok, d)

    # --- 14. 结局记账：让 simulate 丢掉一条结局 ---
    def drop_one(*args: Any, **kw: Any):
        tr = original_sim(*args, **kw)
        if tr.outcomes:
            tr.outcomes = tr.outcomes[:-1]
        return tr

    with _patched(simulate, "simulate", drop_one):
        ok, d = run_case("outcomes_accounted_for_every_request")
        record("outcomes_accounted_for_every_request", ok, d)

    # --- 15. KV 背压读数：让 metrics 返回负数 ---
    original_compute = metrics_mod.compute

    def negative_stall(*args: Any, **kw: Any):
        m = original_compute(*args, **kw)
        return type(m)(**{**m.to_dict(), "n_decode_stalled": -1})

    with _patched(metrics_mod, "compute", negative_stall):
        ok, d = run_case("kv_stall_fuse_reading_recorded")
        record("kv_stall_fuse_reading_recorded", ok, d)

    # --- 16. 空间统计：返回一个硬编码的错数 ---
    with _patched(strat, "space_stats",
                  lambda: {"raw_space": 1, "valid_space": 1,
                           "prune_frac": 0.0, "pruned": 0,
                           "pruned_by_rule": {}, "axis_sizes": {}}):
        ok, d = run_case("strategy_space_stats_are_computed")
        record("strategy_space_stats_are_computed", ok, d)

    # --- 17. 门槛：把 evaluate 换成「永远通过」---
    with _patched(acceptance, "evaluate",
                  lambda c: {"n_checks": 1, "n_passed": 1, "n_failed": 0,
                             "all_passed": True,
                             "checks": [{"name": k, "passed": True,
                                         "threshold": None, "measured": None,
                                         "note": ""}
                                        for k in ("min_frontier_points",
                                                  "min_feasible",
                                                  "min_search_gain_vs_random",
                                                  "max_duplicate_trials",
                                                  "min_adaptive_comparisons",
                                                  "max_adaptive_regret_pct",
                                                  "min_controller_probes",
                                                  "max_unaccounted_trials",
                                                  "min_sid_unique")]}):
        ok, d = run_case("acceptance_thresholds_can_fail")
        record("acceptance_thresholds_can_fail", ok, d)

    # --- 18. 报告可追溯：篡改一条 claim ---
    if _has_claims():
        import json as _json

        original_read = emit.read_json

        def tampered(rel: Any):
            obj = original_read(rel)
            if str(rel).endswith("report_claims.json"):
                obj = _json.loads(_json.dumps(obj))
                obj["claims"][0]["value"] = "__tampered__"
            return obj

        with _patched(emit, "read_json", tampered):
            ok, d = run_case("report_claims_match_artifacts")
            record("report_claims_match_artifacts", ok, d)

    # --- 19. 请求流签名：给 generate 加一个 strategy 参数 ---
    original_gen = workload.generate

    def gen_with_strategy(cfg: Any, strategy: Any = None):
        return original_gen(cfg)

    with _patched(workload, "generate", gen_with_strategy):
        ok, d = run_case("request_stream_identical_across_strategies")
        record("request_stream_identical_across_strategies", ok, d)

    # --- 20. 只读入口：让一个子命令复刻那次真实的翻车 ---
    import serving.cli as _cli

    def boom(args: Any) -> int:
        """复刻 `cmd_ladder` 曾经的那个 bug。"""
        raise KeyError("P99")

    with _patched(_cli, "cmd_ladder", boom):
        ok, d = run_case("readonly_subcommands_all_run")
        record("readonly_subcommands_all_run", ok, d)

    # 反向对照：子命令全部正常时必须保持绿。
    # 没有这一条，一个「对任何输入都红」的伪判据同样能通过上面那关。
    with _patched(_cli, "cmd_ladder", lambda args: 0):
        ok, d = run_case("readonly_subcommands_all_run")
        record_control("readonly_subcommands_all_run", ok, d)

    # --- 21. check 的活性：让可行性判定恒真（阈值就进不去了）---
    import serving.constraints as _cons
    original_make_trial = _cons.make_trial

    def always_feasible(tid: Any, strategy: Any, metrics: Any,
                        cfg: Any, source: str) -> Any:
        """坏实现：不管 SLO 多严都判可行。"""
        t = original_make_trial(tid, strategy, metrics, cfg, source)
        t.feasible = True
        t.violations = ()
        return t

    with _patched(_cons, "make_trial", always_feasible):
        ok, d = run_case("check_reevaluates_under_current_thresholds")
        record("check_reevaluates_under_current_thresholds", ok, d)

    # --- 22. 来源记录：塞一个未声明的「主机名」进去 ---
    bad3 = copy.deepcopy(ctx)
    if bad3.get("lineage") is not None:
        bad3["lineage"]["extra"]["host"] = "some-machine"
        ok, d = _run_with(CASES["lineage_extra_fields_declared"], bad3)
        record("lineage_extra_fields_declared", ok, d)

    # --- 23. 双口径：让「组内最小」大过「组内某点」（不可能成立）---
    import serving.expectations as _exp
    original_min_p99 = _exp._min_p99

    def bogus_min_p99(trials: Any, pred: Any) -> Any:
        """坏实现：最小值比组内点还大 —— 数学上不可能。"""
        v = original_min_p99(trials, pred)
        return None if v is None else v + 1e9

    with _patched(_exp, "_min_p99", bogus_min_p99):
        ok, d = run_case("expectations_report_both_metric_views")
        record("expectations_report_both_metric_views", ok, d)

    # --- 24. E3 的受控 A/B：把 `best_chunk` 改成不是 argmin 的档 ---
    # 反例直接篡改上下文里的受控 A/B 结果（不改代码）——
    # 这正是「结论与它引用的表不是同一份数据」那类错的样子。
    bad4 = copy.deepcopy(ctx)
    _ab = (bad4.get("expectations_ctx") or {}).get("chunk_ablation")
    if _ab:
        sweep = {int(k): float(v) for k, v in _ab["p99_e2e_ms"].items()
                 if int(k) != 0}
        wrong = max(sweep, key=lambda k: sweep[k])   # 最差的一档
        _ab["best_chunk"] = wrong
        _ab["best_chunk_p99_ms"] = sweep[wrong]
        ok, d = _run_with(CASES["expectations_report_both_metric_views"], bad4)
        record("expectations_report_both_metric_views", ok, d)

    # --- 25. 临时文件清理：让 prune 变成「什么都不删」---
    import serving.emit as _emit

    def noop_prune(rel: Any, keep: Any) -> list[str]:
        """坏实现：一个文件都不删。"""
        return []

    with _patched(_emit, "prune_out_dir", noop_prune):
        ok, d = run_case("scratch_files_are_pruned")
        record("scratch_files_are_pruned", ok, d)

    # --- 26. 子命令读写标记：抹掉一个标记（README 的 A.3 契约表就核不动了）---
    bad_desc = dict(_cli._SUBCMD_DESC)
    bad_desc["list"] = "列出 out/ 里的全部产物"     # 两个标记都没了
    with _patched(_cli, "_SUBCMD_DESC", bad_desc):
        ok, d = run_case("subcommand_help_declares_readwrite")
        record("subcommand_help_declares_readwrite", ok, d)

    # 反向对照：换一种措辞但标记还在 ⇒ 必须保持绿。
    # 没有这一条，「对任何 description 都红」的伪判据也能过上一关。
    ok_desc = dict(_cli._SUBCMD_DESC)
    ok_desc["list"] = "列出 out/ 里的全部产物。**只读**：不写任何文件（措辞变体）"
    with _patched(_cli, "_SUBCMD_DESC", ok_desc):
        ok, d = run_case("subcommand_help_declares_readwrite")
        record_control("subcommand_help_declares_readwrite", ok, d)

    n_red = sum(1 for c in checks if c["went_red"])
    n_green = sum(1 for c in controls if c["stayed_green"])
    covered = {c["case"] for c in checks}
    return {
        "n_checked": len(checks),
        "n_went_red": n_red,
        "all_went_red": n_red == len(checks) and bool(checks),
        #: 反向对照：合法输入下必须保持绿的用例（防止「对什么都红」的判据）
        "n_controls": len(controls),
        "n_stayed_green": n_green,
        "all_controls_green": n_green == len(controls),
        "controls": controls,
        "coverage_frac": len(covered) / len(CASES) if CASES else 0.0,
        "checks": checks,
        "uncovered": sorted(set(CASES) - covered),
        "note": ("只对**能便宜构造反例**的用例做了自检；"
                 "未覆盖的用例列在 `uncovered` 里。"
                 "「全部变红」是对**已覆盖的**那些而言 —— "
                 "覆盖比例见 `coverage_frac`。"
                 "`controls` 是反向对照：灌合法输入时判据必须保持绿，"
                 "用来排除「对任何输入都红」的伪判据"),
    }


# --------------------------------------------------------------------------
# 自检用的小工具
# --------------------------------------------------------------------------


def invariants_self() -> Any:
    """拿到本模块自身 —— 用于临时替换它命名空间里被 import 进来的名字。"""
    import sys
    return sys.modules[__name__]


class _patched:
    """临时替换模块属性。**必须能嵌套**（自检里会嵌套使用）。"""

    def __init__(self, mod: Any, attr: str, value: Any) -> None:
        self.mod, self.attr, self.value = mod, attr, value
        self.had = hasattr(mod, attr)
        self.old = getattr(mod, attr, None)

    def __enter__(self) -> Any:
        setattr(self.mod, self.attr, self.value)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.had:
            setattr(self.mod, self.attr, self.old)
        else:
            delattr(self.mod, self.attr)


def _run_with(fn: Callable[[dict[str, Any]], tuple[bool, str]],
              ctx: dict[str, Any]) -> tuple[bool, str]:
    try:
        return fn(ctx)
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _flat_ladder(original: Callable, trials: Any, cfg: Any) -> dict[str, Any]:
    """假阶梯：可行点数恒定 ⇒ 单调性满足但「没有任何约束绑住」。"""
    base = original(trials, cfg)
    for axis in ("latency_axis", "vram_axis"):
        for row in base[axis]:
            row["n_feasible"] = 3
    return base


def _blind_sim(original: Callable) -> Callable:
    """假模拟器：忽略传进来的策略，永远跑同一条固定策略。"""
    fixed = Strategy(8, True, 0, 8, "fifo", 100000.0, 512, 0, "none", "always")

    def blind(strategy: Any, reqs: Any, hw: Any, mspec: Any, dv: Any,
              cfg: Any, controller: Any = None) -> Any:
        return original(fixed, reqs, hw, mspec, dv, cfg, controller)

    return blind


def _interpolating_pct() -> Callable:
    """假分位数：线性插值 —— 与 nearest-rank 口径不同。"""
    def pct(values: list[float], q: float) -> float:
        if not values:
            return float("nan")
        xs = sorted(values)
        pos = q * (len(xs) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(xs) - 1)
        frac = pos - lo
        return xs[lo] + (xs[hi] - xs[lo]) * frac

    return pct


def _bool_blind_fmt() -> Callable:
    """假格式化：先判 int —— `True` 会变成 `"1"`，与 `decode_batch=1` 撞形。"""
    def fmt(value: Any) -> str:
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return f"{value:g}"
        return str(value)

    return fmt


def _naive_normalize() -> Callable:
    """假归一化：跨度 0 时直接除 —— 产生 NaN。"""
    def normalize(points: Any, lo: Any = None, hi: Any = None):
        pts = list(points)
        if not pts:
            return [], list(lo or []), list(hi or [])
        m = len(pts[0])
        lo_l = list(lo) if lo is not None else [min(p[a] for p in pts)
                                                for a in range(m)]
        hi_l = list(hi) if hi is not None else [max(p[a] for p in pts)
                                                for a in range(m)]
        out = [[(p[a] - lo_l[a]) / (hi_l[a] - lo_l[a]) for a in range(m)]
               for p in pts]
        return out, lo_l, hi_l

    return normalize


def _empty_trace() -> Any:
    from .schema import Trace
    return Trace(sid="", n_requests=0)


def _has_claims() -> bool:
    try:
        return bool(emit.read_json("out/report_claims.json").get("claims"))
    except Exception:  # noqa: BLE001
        return False
