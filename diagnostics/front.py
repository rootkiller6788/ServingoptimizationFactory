"""一次性诊断（跑完即弃）：在候选工作点上，3 目标前沿到底有多少信号。

只看两件事：
1. 可行点够不够（acceptance.min_feasible = 12）
2. 前沿点数与**每个目标轴的散布**（若某轴散布 ≈ 0，它就没有信息量）
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, constraints, metrics, model, objective,  # noqa: E402
                     pareto, simulate, strategy as strat, workload)
from serving.rng import Rng  # noqa: E402


def sample(cfg: dict, n: int, seed: int):
    rng = Rng(seed)
    out, seen = [], set()
    guard = 0
    while len(out) < n and guard < n * 200:
        guard += 1
        s = strat.random_strategy(rng)
        if s.sid in seen:
            continue
        seen.add(s.sid)
        out.append(s)
    return out


def run(cfg: dict, hw, ms, dv, rate: float, n: int) -> None:
    cfg = config.load_config(overrides={
        "workload": {"arrival_rate": rate, "n_requests": n}})
    reqs = workload.generate(cfg)
    trials = []
    for s in sample(cfg, 60, 4242):
        tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
        m = metrics.compute(tr, s, hw, dv, cfg, reqs)
        trials.append(constraints.make_trial(f"t{len(trials):03d}", s, m, cfg,
                                             "probe"))
    feas = [t for t in trials if t.feasible]
    print(f"\n===== rate={rate}  n_req={n}  可行 {len(feas)}/{len(trials)}")
    viol: dict[str, int] = {}
    for t in trials:
        for v in t.violations:
            viol[v] = viol.get(v, 0) + 1
    print(f"  违规分布: {viol}")
    for axis in ("thr", "p99e2e", "vram"):
        pass
    for name, get in (("throughput_tps", lambda m: m.throughput_tps),
                      ("p99_e2e_ms", lambda m: m.p99_e2e_ms),
                      ("vram_peak_mb", lambda m: m.vram_peak_mb),
                      ("mean_batch", lambda m: m.mean_batch)):
        xs = [get(t.metrics) for t in trials]
        xs_s = sorted(xs)
        print(f"  {name:>16}: min {xs_s[0]:9.2f}  p50 {xs_s[len(xs)//2]:9.2f}  "
              f"max {xs_s[-1]:9.2f}  spread {xs_s[-1]-xs_s[0]:9.2f}")
    if feas:
        xs = [t.metrics.throughput_tps for t in feas]
        print(f"  可行集 throughput: min {min(xs):.1f} max {max(xs):.1f} "
              f"spread {max(xs)-min(xs):.1f}")
        xs = [t.metrics.p99_e2e_ms for t in feas]
        print(f"  可行集 p99_e2e   : min {min(xs):.0f} max {max(xs):.0f} "
              f"spread {max(xs)-min(xs):.0f}")
        xs = [t.metrics.vram_peak_mb for t in feas]
        print(f"  可行集 vram      : min {min(xs):.0f} max {max(xs):.0f} "
              f"spread {max(xs)-min(xs):.0f}")
    annotated = pareto.annotate(trials, feasible_only=True)
    fr = [t for t in annotated if t.on_frontier]
    print(f"  3D 前沿点（可行内）: {len(fr)}")
    for t in sorted(fr, key=lambda t: -t.metrics.throughput_tps)[:8]:
        print(f"    {t.strategy.sid:<50} thr {t.metrics.throughput_tps:7.1f} "
              f"p99 {t.metrics.p99_e2e_ms:7.0f} vram {t.metrics.vram_peak_mb:6.0f}")


def main() -> int:
    base = config.load_config()
    hw = model.load_hardware(base["deployment"]["hardware"])
    ms = model.load_model(base["deployment"]["model"])
    dv = model.derive(ms)
    for rate in (1.0, 1.5, 2.0, 3.0):
        run(base, hw, ms, dv, rate, 240)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
