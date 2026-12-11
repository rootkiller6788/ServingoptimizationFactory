"""一次性脚本（跑完即弃）：只看闭环对照那一段的读数。

存在的理由：跑整条流水线要几十秒，而调试控制器时只需要看
「四个场景 × 两个基准」这一张表。把范围压到最小，
才能在一次迭代里看清「这次改动到底动了什么」。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, constraints, metrics, model,  # noqa: E402
                     pipeline, simulate, strategy, workload)


def main() -> int:
    cfg = config.load_config(overrides={
        "search": {"budget": 60, "init_points": 16},
        "workload": {"n_requests": 300},
    })
    print("defaults match :", config.assert_defaults_match_file() or "OK")
    print("validate       :", config.validate(cfg) or "OK")
    print("cross          :", config.cross_constraints(cfg) or "OK")

    hw = model.load_hardware(cfg["deployment"]["hardware"],
                             cfg["paths"]["hardware_dir"])
    ms = model.load_model(cfg["deployment"]["model"],
                          cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    reqs = workload.generate(cfg)
    ev = pipeline._Evaluator(cfg, hw, ms, dv, reqs)

    searchers = pipeline.strat_search_build(cfg)
    res = [pipeline.searcher_run(s, cfg, ev) for s in searchers]
    merged = pipeline._merge_trials(res)
    pareto = __import__("serving.pareto", fromlist=["x"])
    ref = pareto.reference_point([pipeline.objectives_of(t.metrics)
                                  for t in merged if t.feasible]) \
        if any(t.feasible for t in merged) else [0.0, 0.0, 0.0]
    trials = pareto.annotate(merged, ref)
    feas = [t for t in trials if t.feasible]
    front = [t for t in trials if t.rank == 0 and t.feasible]
    rec = pipeline._recommended(front)
    print(f"feasible {len(feas)} frontier {len(front)} "
          f"rec={None if rec is None else rec.strategy.sid}")

    bases = pipeline._adaptive_bases(feas, rec)
    print("bases:", [(lbl, s.sid, s.batch_size, s.draft_model) for lbl, s in bases])

    ad = pipeline._adaptive_experiment(ev, bases, cfg)
    print(f"\nn_switches = {ad['n_switches']}")
    hdr = (f"{'base':<12} {'scenario':<13} {'kind':<7} {'x':>4} "
           f"{'f_thr':>8} {'a_thr':>8} {'thr_d%':>8} "
           f"{'f_p99':>9} {'a_p99':>9} {'p99_d%':>8} {'sw':>3}")
    print(hdr)
    for c in ad["comparisons"]:
        print(f"probe={c.get('n_probes')} conv={c.get('converged')} "
              f"chunk {c.get('base_chunk')}->{c.get('final_chunk')}", end=" | ")
        print(f"{c.get('base',''):<12} {c['scenario']:<13} {c.get('kind',''):<7} "
              f"{c.get('factor',1.0):>4g} "
              f"{c['fixed']['throughput_tps']:>8.1f} "
              f"{c['adaptive']['throughput_tps']:>8.1f} "
              f"{_f(c['throughput_delta_pct']):>8} "
              f"{c['fixed']['p99_e2e_ms']:>9.0f} "
              f"{c['adaptive']['p99_e2e_ms']:>9.0f} "
              f"{_f(c['p99_delta_pct']):>8} "
              f"{sum(1 for s in ad['switches'] if s['base']==c.get('base') and s['scenario']==c['scenario']):>3}")
    print("\nswitches:")
    for s in ad["switches"]:
        print(f"  {s.get('base',''):<12} {s['scenario']:<13} step={s['step']:>4} "
              f"{s['from_chunk']}->{s['to_chunk']} "
              f"p95={s['p95_ms']} q={s['queue_avg']} kv={s['kv_util']} "
              f"done={s['done_in_window']} {s['reason']}")
    return 0


def _f(x: float | None) -> str:
    return "—" if x is None else f"{x:+.1f}"


if __name__ == "__main__":
    raise SystemExit(main())
