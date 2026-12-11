"""一次性诊断（跑完即弃）：VRAM 上限该定在哪，才能让「显存」这条约束
也是 binding 的（否则 ladder 的 vram 半边会是一条平线 —— 一个
「从不触发的保险丝」）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, constraints, metrics, model, pareto,  # noqa: E402
                     simulate, strategy as strat, workload)
from serving.rng import Rng  # noqa: E402


def sample(n: int, seed: int):
    rng = Rng(seed)
    out, seen = [], set()
    guard = 0
    while len(out) < n and guard < n * 300:
        guard += 1
        s = strat.random_strategy(rng)
        if s.sid in seen:
            continue
        seen.add(s.sid)
        out.append(s)
    return out


def main() -> int:
    base = config.load_config()
    hw = model.load_hardware(base["deployment"]["hardware"])
    ms = model.load_model(base["deployment"]["model"])
    dv = model.derive(ms)

    POP = sample(64, 31337)
    cfg = config.load_config(overrides={"workload": {"arrival_rate": 3.0,
                                                     "n_requests": 400}})
    reqs = workload.generate(cfg)
    cached = []
    for s in POP:
        tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
        cached.append((s, metrics.compute(tr, s, hw, dv, cfg, reqs)))

    all_vram = sorted(m.vram_peak_mb for _s, m in cached)
    print(f"vram_peak 全样本: min {all_vram[0]:.0f} "
          f"p25 {all_vram[len(all_vram)//4]:.0f} "
          f"p50 {all_vram[len(all_vram)//2]:.0f} "
          f"p75 {all_vram[3*len(all_vram)//4]:.0f} max {all_vram[-1]:.0f}")

    for limit in (6600.0, 6800.0, 6900.0, 7000.0, 7200.0):
        cfg2 = config.load_config(overrides={
            "workload": {"arrival_rate": 3.0, "n_requests": 400},
            "slo": {"vram_mb_max": limit}})
        trials = [constraints.make_trial(f"t{i:03d}", s, m, cfg2, "probe")
                  for i, (s, m) in enumerate(cached)]
        feas = [t for t in trials if t.feasible]
        viol: dict[str, int] = {}
        for t in trials:
            for v in t.violations:
                viol[v] = viol.get(v, 0) + 1
        pareto.annotate(trials, feasible_only=True)
        fr = [t for t in trials if t.on_frontier]
        print(f"\n vram_mb_max={limit:6.0f}  可行 {len(feas):2d}/{len(trials)}  "
              f"前沿 {len(fr):2d}  {viol}")
        if feas:
            xs = sorted(t.metrics.throughput_tps for t in feas)
            ys = sorted(t.metrics.p99_e2e_ms for t in feas)
            zs = sorted(t.metrics.vram_peak_mb for t in feas)
            print(f"    thr  {xs[0]:7.1f}..{xs[-1]:7.1f} | "
                  f"p99 {ys[0]:7.0f}..{ys[-1]:7.0f} | "
                  f"vram {zs[0]:6.0f}..{zs[-1]:6.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
