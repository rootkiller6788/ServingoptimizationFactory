"""命令行。

⚠️ **只读子命令不得写任何文件。** 判据是「跑完一串只读子命令之后，
`out/` 逐位不变」—— 这条在 README 的验收清单里。所以只读命令
一律走 `emit.read_json` / 直接打印，不碰 `write_*`。

子命令一览：

| 命令 | 读什么 | 干什么 |
| --- | --- | --- |
| `run` | 配置 | 跑完整条流水线，落盘 `out/` |
| `explain` | `out/strategy.json` | **从产物重建策略并复算指标**，与产物里的读数对比 |
| `frontier` | `out/frontier.json` | 打印前沿表 |
| `compare` | `out/searchers.json` | 打印搜索器对照 |
| `ladder` | `out/ladder.json` | 打印约束阶梯 |
| `adaptive` | `out/adaptive.json` | 打印闭环对照 |
| `dag` | `out/lineage.json` | 打印血缘 DAG |
| `check` | `out/*` | 重跑门槛与对抗用例（**不写盘**） |
| `list` | `out/` | 列出产物 |

`explain` 是本项目「产物不是日志、是一份可加载的配置」这句话的**证据**：
它不信任产物里的读数，而是拿产物里的策略**重跑一遍**再对比。
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import (acceptance, config, constraints, emit, invariants,
               metrics as M, model, pareto, pipeline, simulate, workload)
from .schema import Strategy


def _print_table(headers: list[str], rows: list[list[Any]]) -> None:
    widths = [len(h) for h in headers]
    cells = [[_cell(c) for c in r] for r in rows]
    for r in cells:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    line = "  ".join("-" * w for w in widths)
    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    print(line)
    for r in cells:
        print("  ".join(c.ljust(widths[i]) for i, c in enumerate(r)))


def _cell(v: Any) -> str:
    if isinstance(v, bool):
        return "Y" if v else "n"
    if isinstance(v, float):
        if v != v:
            return "nan"
        return f"{v:.4g}"
    return str(v)


def _load_cfg_from_strategy(doc: dict[str, Any]) -> dict[str, Any]:
    """从 `out/strategy.json` 重建一份足以复算的配置。

    ⚠️ 这是「产物自包含」的落地点。重建用的**只有产物里的字段** ——
    如果这里偷偷读了 `configs/default.json`，那「产物可以独立加载」
    就只是句口号：改一次配置，旧产物就复算不出来了。
    """
    return config.load_config(overrides={
        "seed": doc["seed"],
        "deployment": {
            "hardware": doc["deployment"]["hardware"]["name"],
            "model": doc["deployment"]["model"]["name"],
        },
        "slo": dict(doc["slo"]),
        "workload": json.loads(json.dumps(doc["workload_params"])),
    })


# --------------------------------------------------------------------------
# 子命令
# --------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    out = pipeline.run()
    acc = out["acceptance"]
    inv = out["invariants"]
    exp = out["expectations"]
    print(f"模拟 {out['n_simulations']} 次，用时 {out['elapsed_s']:.1f}s")
    print(f"试验 {out['n_trials']} 条：可行 {out['n_feasible']}，"
          f"前沿 {out['n_frontier']}")
    print(f"推荐策略 {out['recommended_sid'] or '（无可行点）'}")
    print(f"门槛 {acc['n_passed']}/{acc['n_checks']}，"
          f"对抗用例 {inv['n_passed']}/{inv['n_cases']}，"
          f"期望被推翻 {exp['n_falsified']}/{exp['n']}")
    for c in acc["checks"]:
        if not c["passed"]:
            print(f"  [门槛未过] {c['name']}: {c['measured']} "
                  f"(阈值 {c['threshold']})")
    for c in inv["cases"]:
        if not c["passed"]:
            print(f"  [用例失败] {c['name']}: {c['detail']}")
    st = inv.get("self_test", {})
    if st and not st.get("all_went_red"):
        print(f"  [元用例] {st.get('n_went_red')}/{st.get('n_checked')} "
              f"条被证实会红 —— 有用例在反例下仍然绿")
    if st and st.get("n_controls") and not st.get("all_controls_green"):
        print(f"  [元用例] 反向对照 {st.get('n_stayed_green')}/"
              f"{st.get('n_controls')} 条在合法输入下保持绿 —— "
              f"有判据对合法输入也红")
    return 0 if out["ok"] else 1


def cmd_explain(args: argparse.Namespace) -> int:
    doc = emit.read_json(pipeline.ARTIFACTS["strategy"])
    if not doc.get("strategy"):
        print("产物里没有推荐策略（可行域为空）")
        return 1
    s = Strategy.from_dict(doc["strategy"])
    cfg = _load_cfg_from_strategy(doc)
    hw = model.load_hardware(cfg["deployment"]["hardware"],
                             cfg["paths"]["hardware_dir"])
    ms = model.load_model(cfg["deployment"]["model"], cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    reqs = workload.generate(cfg)
    trace = simulate.simulate(s, reqs, hw, ms, dv, cfg)
    recomputed = M.compute(trace, s, hw, dv, cfg, reqs)

    stored = doc["metrics"]
    print(f"策略 {s.sid}")
    print(f"  {s.describe()}")
    print(f"  校验和 {doc.get('checksum')}")
    print()
    print("字段                  产物里的        重算的          一致")
    print("--------------------  --------------  --------------  ----")
    same = True
    for key in sorted(stored):
        a, b = stored[key], recomputed.to_dict()[key]
        ok = (a == b) if not isinstance(a, float) else (
            (a != a and b != b) or abs(a - b) <= 1e-9 * max(1.0, abs(a)))
        same = same and ok
        print(f"{key:<20}  {_cell(a):>14}  {_cell(b):>14}  "
              f"{'✓' if ok else '✗'}")
    print()
    print("逐位相同：", "是" if same else "**否** —— 产物与重算不一致")
    ok, viol = constraints.evaluate(recomputed, cfg)
    print(f"可行性：{'可行' if ok else '不可行 ' + str(viol)}")
    print(f"请求流指纹：{workload.summarize(cfg, reqs)['fingerprint']}")
    return 0 if same else 1


def cmd_frontier(args: argparse.Namespace) -> int:
    doc = emit.read_json(pipeline.ARTIFACTS["frontier"])
    pts = doc["points"]
    print(f"前沿 {doc['n_points']} 个点，"
          f"超体积 {doc['summary']['hypervolume']:.4g}，"
          f"间距 {doc['summary']['spacing']:.4f}")
    print(f"推荐（膝点）{doc['summary']['knee_sid']}")
    print()
    _print_table(
        ["#", "sid", "thr", "p99_e2e", "vram", "batch", "chunk", "spec",
         "adm"],
        [[i, p["strategy"]["sid"], p["metrics"]["throughput_tps"],
          p["metrics"]["p99_e2e_ms"], p["metrics"]["vram_peak_mb"],
          p["strategy"]["batch_size"], p["strategy"]["prefill_chunk"],
          f"{p['strategy']['spec_depth']}/{p['strategy']['draft_model']}",
          p["strategy"]["admission"]]
         for i, p in enumerate(pts)])
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    doc = emit.read_json(pipeline.ARTIFACTS["searchers"])
    print(f"参考点 {doc['reference_point']}")
    print(f"最优 / 随机基线 = {doc['gain_over_baseline']:.4f}")
    print()
    _print_table(
        ["searcher", "eval", "dup", "feasible", "frontier", "hv",
         "best_thr", "best_p99"],
        [[r["searcher"], r["n_evaluated"], r["n_duplicates"], r["n_feasible"],
          r["n_frontier"], r["hypervolume"], r["best_throughput_tps"],
          r["best_p99_ms"]] for r in doc["rows"]])
    return 0


def cmd_ladder(args: argparse.Namespace) -> int:
    doc = emit.read_json(pipeline.ARTIFACTS["ladder"])
    print(f"基准 P99 ≤ {doc['base']['p99_max_ms']:.0f} ms，"
          f"显存 ≤ {doc['base']['vram_max_mb']:.0f} MB")
    for axis, binding, label in (("latency_axis", "latency_binding", "P99"),
                                 ("vram_axis", "vram_binding", "显存")):
        print(f"\n{label} 轴（binding={doc[binding]}）")
        _print_table(
            ["factor", "limit", "feasible", "frontier", "best_thr",
             "best_p99"],
            [[r["factor"],
              r["p99_max_ms"] if axis == "latency_axis" else r["vram_max_mb"],
              r["n_feasible"], r["n_frontier"], r["best_throughput_tps"],
              r["best_p99_ms"]] for r in doc[axis]])
    return 0


def cmd_adaptive(args: argparse.Namespace) -> int:
    doc = emit.read_json(pipeline.ARTIFACTS["adaptive"])
    if not doc.get("comparisons"):
        print("未运行闭环对照")
        return 0
    bases = "、".join(f"{b['label']}({b['sid']},batch={b['batch_size']})"
                     for b in doc.get("bases", []))
    print(f"基准 {bases}；切换 {doc['n_switches']} 次")
    _print_table(
        ["base", "scenario", "kind", "x", "fixed_thr", "adapt_thr", "thr_d%",
         "fixed_p99", "adapt_p99", "p99_d%"],
        [[c.get("base", ""), c["scenario"], c.get("kind", ""),
          c.get("factor", 1.0), c["fixed"]["throughput_tps"],
          c["adaptive"]["throughput_tps"], c["throughput_delta_pct"],
          c["fixed"]["p99_e2e_ms"], c["adaptive"]["p99_e2e_ms"],
          c["p99_delta_pct"]] for c in doc["comparisons"]])
    if doc.get("switches"):
        print("\n最近的切换：")
        for sw in doc["switches"][:10]:
            print(f"  {sw.get('base','')} {sw['scenario']} step={sw['step']} "
                  f"batch={sw['batch_size']} {sw.get('reason','')}")
    return 0


def cmd_dag(args: argparse.Namespace) -> int:
    lin = emit.read_json(pipeline.ARTIFACTS["lineage"])
    wl = emit.read_json(pipeline.ARTIFACTS["workload"])
    print("血缘 DAG")
    print(f"  config({lin['config_fingerprint']})")
    print(f"    + code({lin['code']['combined']}, "
          f"{lin['code']['n_files']} files)")
    print(f"    + seed({lin['seed']}) + workload({wl['fingerprint']})")
    print(f"      -> {lin['extra']['n_simulations']} 次模拟")
    print(f"        -> trials -> frontier -> strategy")
    print(f"        -> ladder / adaptive / expectations / acceptance")
    print(f"        -> report + report_claims -> invariants")
    print(f"\nenvironment: python {lin['environment']['python']} / "
          f"{lin['environment']['platform']}")
    print(f"third_party_deps: {lin['environment']['third_party_deps']}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    root = emit.resolve(config.load_config()["paths"]["out_dir"])
    if not root.exists():
        print("out/ 不存在 —— 先跑 `run`")
        return 1
    for p in sorted(root.rglob("*")):
        if p.is_file():
            print(f"  {str(p.relative_to(root)).replace(chr(92), '/'):<32} "
                  f"{p.stat().st_size:>9} B")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """按**当前配置**重跑门槛，**不写盘、不重跑模拟**。

    ⚠️ 它刻意**不重新模拟**：读数已经在 `out/trials.json` 里，而重跑
    360 条要 ~65 s —— `check` 的用途恰恰是「改完阈值立刻看门槛过不过」，
    那时候不该等一次全量。实测这条差别很大：早期版本在这里重算全部
    试验，导致它出现在对抗用例里之后，`run` 从 65 s 涨到 272 s。

    但它**会用当前配置重判可行性、重算前沿** —— 否则改了 `p99_max_ms`
    之后，`check` 会拿旧配置下的 `feasible` 标志去回答新阈值的问题，
    那是口径不一致（判据与声明指的不是同一个对象）。

    分工：
    - `check`：门槛与阈值（快，可用新阈值反复跑）
    - `explain`：产物可复现（重跑**一条**策略并逐位对比，`逐位相同：是`）
    """
    cfg = config.load_config()
    try:
        trials_doc = emit.read_json(pipeline.ARTIFACTS["trials"])
    except FileNotFoundError:
        print("out/trials.json 不存在 —— 先跑 `run`")
        return 1
    from .constraints import make_trial
    trials = []
    for d in trials_doc["trials"]:
        s = Strategy.from_dict(d["strategy"])
        m = M.Metrics.from_dict(d["metrics"])
        trials.append(make_trial(d["tid"], s, m, cfg, d["source"]))
    pareto.annotate(trials, feasible_only=True)
    feas = [t for t in trials if t.feasible]
    sdoc = emit.read_json(pipeline.ARTIFACTS["searchers"])
    rows = sdoc["rows"]
    baseline = next((r["hypervolume"] for r in rows if r["searcher"] == "random"), 0.0)
    best = max((r["hypervolume"] for r in rows), default=0.0)
    worst = min((r["hypervolume"] for r in rows), default=0.0)
    gain = best / baseline if baseline > 0 else 1.0
    worst_gain = worst / baseline if baseline > 0 else 1.0
    adoc = emit.read_json(pipeline.ARTIFACTS["adaptive"])
    deltas = [float(c["p99_delta_pct"]) for c in adoc.get("comparisons", [])
              if c.get("p99_delta_pct") is not None]
    acc = acceptance.evaluate({
        "cfg": cfg, "n_frontier_points": sum(1 for t in trials if t.on_frontier),
        "n_feasible": len(feas), "search_gain_over_random": gain,
        "worst_searcher_gain_vs_random": worst_gain,
        "max_adaptive_regret_pct": max(deltas or [0.0]),
        "n_duplicate_trials": 0,
        "n_adaptive_comparisons": len(adoc.get("comparisons", [])),
        "n_policy_switches": adoc.get("n_switches", 0),
        "n_controller_probes": adoc.get("n_probes", 0),
        "n_unaccounted_trials": acceptance.count_unaccounted(trials),
        "sid_unique_frac": (len({t.strategy.sid for t in trials}) / len(trials))
        if trials else 0.0,
    })
    print(f"门槛 {acc['n_passed']}/{acc['n_checks']}")
    for c in acc["checks"]:
        print(f"  {'✓' if c['passed'] else '✗'} {c['name']:<32} "
              f"{c['measured']} (阈值 {c['threshold']})")
    print("\n对抗用例：见 out/invariants.json（`check` 不重跑它们，"
          "因为其中一条要核对 out/report_claims.json 的完整性）")
    return 0 if acc["all_passed"] else 1


#: 每个子命令的**读写属性**，用两个显式标记之一写明：`会写盘` / `只读`。
#:
#: 为什么必须写 `description=` 而不是只写 `help=`：argparse 只把 `help=` 印在
#: **父级**的 `--help` 里；子命令自己的 `--help` 只印 usage + options，
#: 于是「这个命令写不写盘」在它自己的帮助里读不到。
#: 而 README 的 A.3 契约表要被 `diagnostics/check_readme.py` **逐条机器核**，
#: 判据就是这两个标记 —— 两边必须用同一套词。
#:
#: ⚠️ 为什么不能靠「跑一遍看文件变没变」核：`check` 与 `explain` 都不写盘，
#: 但一个**真的写了盘又写回同一份内容**的命令，用哈希同样看不出来。
#: **哈希能证明「没变」，不能证明「没写」。**
_SUBCMD_DESC: dict[str, str] = {
    "run": "跑完整条流水线（模拟 → 搜索 → 前沿 → 报告），**会写盘**：落盘 out/",
    "explain": "从 out/strategy.json 重建策略并复算指标，逐项对比。**只读**：不写任何文件",
    "frontier": "打印 out/frontier.json 里的 Pareto 前沿表。**只读**：不写任何文件",
    "compare": "打印 out/searchers.json 里的三个搜索器对照。**只读**：不写任何文件",
    "searchers": "同 compare（别名）。**只读**：不写任何文件",
    "ladder": "打印 out/ladder.json 里的约束阶梯（两条轴各放松 5 档）。**只读**：不写任何文件",
    "adaptive": "打印 out/adaptive.json 里的闭环对照（3 基准 × 4 场景）。**只读**：不写任何文件",
    "dag": "打印 out/lineage.json 里的血缘 DAG 与三个指纹。**只读**：不写任何文件",
    "list": "列出 out/ 里的全部产物。**只读**：不写任何文件",
    "check": "按**当前配置**重跑 9 条门槛（读产物里的指标 + 用当前阈值重判可行性），"
             "**只读**：不写盘、不重跑模拟",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="ServingOptimizationFactory —— 调度策略的搜索闭环")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="跑完整条流水线",
                       description=_SUBCMD_DESC["run"])
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("explain", help="从产物重建策略并复算指标",
                       description=_SUBCMD_DESC["explain"])
    e.set_defaults(fn=cmd_explain)

    for name, fn, help_ in (
        ("frontier", cmd_frontier, "打印前沿"),
        ("compare", cmd_compare, "打印搜索器对照"),
        ("searchers", cmd_compare, "同 compare"),
        ("ladder", cmd_ladder, "打印约束阶梯"),
        ("adaptive", cmd_adaptive, "打印闭环对照"),
        ("dag", cmd_dag, "打印血缘 DAG"),
        ("list", cmd_list, "列出产物"),
        ("check", cmd_check, "重跑门槛（不写盘）"),
    ):
        sp = sub.add_parser(name, help=help_, description=_SUBCMD_DESC[name])
        sp.set_defaults(fn=fn)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
