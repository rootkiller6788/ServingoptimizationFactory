"""一次性脚本（跑完即弃）：E5「搜索优于随机」为什么被推翻。

两种可能，必须分开：
  (a) **小预算假象** —— 随机只是先到，给足预算进化/贝叶斯会反超。
      若如此，E5 的正确写法是「搜索在 budget>=X 时才划算」。
  (b) **结构性** —— 随机赢在**可行点产量**上，而可行域是两条约束
      切出来的薄壳。搜索器若把预算花在不可行区，超体积永远补不回来。

判据：沿预算扫描，看**每个搜索器的可行点产量**与**超体积**。
若可行点产量排序不随预算翻转，则 (b)；若翻转，则 (a)。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, model, pareto, pipeline, workload  # noqa: E402

BUDGETS = (120, 240, 480, 960)


def main() -> int:
    base = config.load_config()
    hw = model.load_hardware(base["deployment"]["hardware"],
                             base["paths"]["hardware_dir"])
    ms = model.load_model(base["deployment"]["model"],
                          base["paths"]["models_dir"])
    dv = model.derive(ms)
    reqs = workload.generate(base)
    print(f"workload n_requests={len(reqs)}  space={base['search']['budget']}")

    for budget in BUDGETS:
        cfg = config.load_config(overrides={
            "search": {"budget": budget, "init_points": min(24, budget // 5)},
        })
        ev = pipeline._Evaluator(cfg, hw, ms, dv, reqs)
        searchers = pipeline.strat_search_build(cfg)
        t0 = time.time()
        res = [pipeline.searcher_run(s, cfg, ev) for s in searchers]
        merged = pipeline._merge_trials(res)
        feas = [t for t in merged if t.feasible]
        ref = pareto.reference_point([pipeline.objectives_of(t.metrics)
                                      for t in feas] or [(0.0, 0.0, 0.0)])
        rows = pipeline._searcher_rows(res, ref, merged)
        dt = time.time() - t0
        base_hv = next(r["hypervolume"] for r in rows if r["searcher"] == "random")
        print(f"\n=== budget={budget}  ({dt:.1f}s, {len(merged)} sims merged) ===")
        print(f"{'searcher':<11} {'feas':>5} {'front':>6} {'hv':>14} "
              f"{'hv/rand':>8} {'bestP99':>9} {'bestTPS':>8}")
        for r in rows:
            print(f"{r['searcher']:<11} {r['n_feasible']:>5} {r['n_frontier']:>6} "
                  f"{r['hypervolume']:>14.4g} "
                  f"{r['hypervolume'] / base_hv:>8.4f} "
                  f"{r['best_p99_ms']:>9.1f} {r['best_throughput_tps']:>8.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
