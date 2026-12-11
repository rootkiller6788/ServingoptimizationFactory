"""一次性脚本（跑完即弃）：闭环参数的可行域在哪。

背景：`min_wins=2` + `probe_period=8` + 静默闸 ⇒ 一次运行只剩 1~2 次探测，
控制器**一次都不动**（安全但惰性）。而 `probe_period=4` 时它又会乱动
（信噪比不足）。两者之间有没有可用的点，只能扫出来看。

读数两条，缺一不可：
  - `sw`  总切换次数（>0 才说明闭环能影响策略）
  - `worst` 各格 |p99 差| 的最大值（安全性的读数，大了就是「帮倒忙」）
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, model, pareto, pipeline,  # noqa: E402
                     strategy as strat, workload)


def main() -> int:
    base_cfg = config.load_config(overrides={"workload": {"n_requests": 300}})
    hw = model.load_hardware(base_cfg["deployment"]["hardware"],
                             base_cfg["paths"]["hardware_dir"])
    ms = model.load_model(base_cfg["deployment"]["model"],
                          base_cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    reqs = workload.generate(base_cfg)

    def rec(**kw):
        d = dict(admission="always", batch_size=8, continuous=True,
                 decode_batch=4, draft_model="tiny", kv_budget_mb=256,
                 max_wait_ms=2000.0, prefill_chunk=128, priority="sjf",
                 spec_depth=6)
        d.update(kw)
        return strat.Strategy(**d)

    bases = [("recommended", rec()),
             ("aggressive", rec(batch_size=32, decode_batch=32,
                                priority="class", kv_budget_mb=1536,
                                draft_model="small", admission="kv_aware")),
             ("mistuned", rec(prefill_chunk=512)),
             ("mistuned_end", rec(prefill_chunk=1024))]

    grid = [(4, 1, 0.02), (4, 2, 0.05), (6, 2, 0.05),
            (8, 1, 0.05), (8, 2, 0.05), (12, 2, 0.05)]
    print(f"{'period':>6} {'wins':>4} {'impr':>5} {'sw':>4} {'probes':>7} "
          f"{'skipQ':>6} {'worst%':>8} {'best%':>7}  moves")
    for period, wins, impr in grid:
        cfg = config.load_config(overrides={
            "workload": {"n_requests": 300},
            "adaptive": {"probe_period": period, "min_wins": wins,
                         "min_improve": impr},
        })
        ev = pipeline._Evaluator(cfg, hw, ms, dv, reqs)
        ad = pipeline._adaptive_experiment(ev, bases, cfg)
        deltas = [c["p99_delta_pct"] for c in ad["comparisons"]
                  if c.get("p99_delta_pct") is not None]
        worst = max(deltas) if deltas else 0.0
        best = min(deltas) if deltas else 0.0
        moves = " ".join(f"{s['from_chunk']}->{s['to_chunk']}"
                         for s in ad["switches"])
        print(f"{period:>6} {wins:>4} {impr:>5} {ad['n_switches']:>4} "
              f"{ad['n_probes']:>7} {ad['n_skip_quiet']:>6} "
              f"{worst:>8.1f} {best:>7.1f}  {moves}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
