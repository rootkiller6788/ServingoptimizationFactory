"""一次性脚本（跑完即弃）：闭环的**跑道**够不够。

已知：`window_steps=24, probe_period=8` 时静默闸吃掉 10~12 个回合，
一次运行只剩 1~2 次探测 ⇒ 控制器一次都不动。而 `probe_period=4`
时它又能动但会动错方向。怀疑是**回合数不够**（不是判据不对），
所以这次扫的是「窗口/块长度」—— 也就是跑道长度。

读数两条：
  - `sw`   总切换次数
  - `right/wrong`  切换方向对不对（用 lever6/lever8 的实测最优档位做参照：
                  推荐基准的好区是 80~96，`mistuned`(512) 应往小走）
  - `worst` 各格 |p99 差| 最大值
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, model, pipeline, strategy as strat,  # noqa: E402
                     workload)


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
             ("mistuned", rec(prefill_chunk=512))]

    grid = [(24, 4, 1.0), (24, 6, 1.0), (16, 4, 1.0), (16, 6, 1.0),
            (12, 4, 1.0), (12, 6, 1.0), (12, 8, 1.0),
            (12, 6, 0.3), (16, 6, 0.3), (24, 8, 0.3)]
    print(f"{'win':>4} {'per':>4} {'qmin':>5} {'sw':>4} {'probes':>7} "
          f"{'skipQ':>6} {'worst%':>8} {'best%':>7}  moves")
    for wsteps, period, qmin in grid:
        cfg = config.load_config(overrides={
            "workload": {"n_requests": 300},
            "adaptive": {"window_steps": wsteps, "probe_period": period,
                         "min_pairs": 3, "min_improve": 0.05,
                         "min_queue_depth": qmin},
        })
        ev = pipeline._Evaluator(cfg, hw, ms, dv, reqs)
        ad = pipeline._adaptive_experiment(ev, bases, cfg)
        deltas = [c["p99_delta_pct"] for c in ad["comparisons"]
                  if c.get("p99_delta_pct") is not None]
        worst = max(deltas) if deltas else 0.0
        best = min(deltas) if deltas else 0.0
        moves = " ".join(f"{s['from_chunk']}->{s['to_chunk']}"
                         for s in ad["switches"])
        print(f"{wsteps:>4} {period:>4} {qmin:>5} {ad['n_switches']:>4} "
              f"{ad['n_probes']:>7} {ad['n_skip_quiet']:>6} "
              f"{worst:>8.1f} {best:>7.1f}  {moves}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
