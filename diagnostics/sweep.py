"""一次性诊断（跑完即弃）：找工作点。

判据（缺一不可）：
- 可行点 ≥ 12（acceptance.min_feasible）
- 可行内非支配点 ≥ 6（acceptance.min_frontier_points）
- **每个目标轴在可行集内都有非零散布** —— 否则那条轴在产物里没有信息量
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

    print("=== KV 容量（预算 × 草稿）")
    for d in ("none", "tiny", "small"):
        row = " ".join(f"{b:5d}->{model.kv_capacity_tokens(hw, dv, b, d):6d}"
                       for b in (256, 512, 1024, 1536))
        print(f"  draft={d:<6} static={model.static_vram_mb(hw, dv, d):6.0f}MB  {row}")

    POP = sample(48, 777)
    for rate in (1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        cfg = config.load_config(overrides={
            "workload": {"arrival_rate": rate, "n_requests": 400}})
        reqs = workload.generate(cfg)
        trials = []
        for s in POP:
            tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
            m = metrics.compute(tr, s, hw, dv, cfg, reqs)
            trials.append(constraints.make_trial(f"t{len(trials):03d}", s, m,
                                                 cfg, "probe"))
        feas = [t for t in trials if t.feasible]
        viol: dict[str, int] = {}
        for t in trials:
            for v in t.violations:
                viol[v] = viol.get(v, 0) + 1
        print(f"\n--- rate={rate}  可行 {len(feas)}/{len(trials)}  {viol}")
        if not feas:
            continue
        for name, get in (("thr ", lambda m: m.throughput_tps),
                          ("p99 ", lambda m: m.p99_e2e_ms),
                          ("vram", lambda m: m.vram_peak_mb)):
            xs = sorted(get(t.metrics) for t in feas)
            print(f"    {name}: min {xs[0]:8.1f} max {xs[-1]:8.1f} "
                  f"spread {xs[-1] - xs[0]:8.1f}")
        pareto.annotate(trials, feasible_only=True)
        fr = [t for t in trials if t.on_frontier]
        print(f"    前沿点 {len(fr)}")
        for t in sorted(fr, key=lambda t: -t.metrics.throughput_tps)[:6]:
            print(f"      {t.strategy.sid:<48} thr {t.metrics.throughput_tps:7.1f} "
                  f"p99 {t.metrics.p99_e2e_ms:7.0f} "
                  f"vram {t.metrics.vram_peak_mb:6.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
