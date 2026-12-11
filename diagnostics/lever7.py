"""一次性脚本（跑完即弃）：chunk 曲线在 96 附近是**光滑的**还是**尖刺的**。

为什么要问这个：`lever6` 测到 `overload_3x` 下
64->17927、96->11973、128->24035 —— 非单调且在 96 处有一个陡降。
两种解释，后果完全不同：

  (a) **真最优**：曲线光滑，96 确实比两侧好 ⇒ 网格该补上 96。
  (b) **步长混叠**：chunk 与「步进结构 / 请求到达节奏」共振，
      96 恰好对上某个周期 ⇒ 换一批请求这个点就没了，
      补进网格等于**把一个伪影写进产物**。

判据：细扫 64..176（步长 16）。光滑 ⇒ (a)；锯齿 ⇒ (b)。
两个基准都测（chunk=0 的激进基准与推荐基准），
因为「最优位置是否依赖基准」本身也是读数。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, metrics as metrics_mod, model,  # noqa: E402
                     pipeline, schema, simulate, strategy as strat, workload)

FINE = (64, 80, 96, 112, 128, 144, 160, 176)


def main() -> int:
    cfg = config.load_config()
    hw = model.load_hardware(cfg["deployment"]["hardware"],
                             cfg["paths"]["hardware_dir"])
    ms = model.load_model(cfg["deployment"]["model"],
                          cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    reqs = workload.generate(cfg)

    rec = json.load(open(ROOT / "out" / "strategy.json",
                         encoding="utf-8"))["strategy"]
    bases = [
        ("recommended", strat.Strategy(**{k: v for k, v in rec.items()
                                         if k in schema.AXIS_ORDER})),
    ]
    # 激进基准：批大、优先级 srpt（`_adaptive_bases` 里那个口径）
    agg = dict(rec)
    agg.update(batch_size=64, priority="srpt", max_wait_ms=2000,
               admission="wait_aware")
    bases.append(("aggressive", strat.Strategy(**{k: v for k, v in agg.items()
                                                if k in schema.AXIS_ORDER})))

    for sc in pipeline.ADAPTIVE_SCENARIOS:
        if sc.name == "steady":
            continue
        stream = pipeline._scenario_stream(reqs, sc)
        print(f"=== {sc.name} (kind={sc.kind}, factor={sc.factor}) ===")
        for label, base in bases:
            print(f"  {label} (batch={base.batch_size}, "
                  f"prio={base.priority}, base_chunk={base.prefill_chunk})")
            line_p, line_t = [], []
            for c in FINE:
                s = strat.Strategy(**{**{k: getattr(base, k)
                                         for k in schema.AXIS_ORDER},
                                      "prefill_chunk": c})
                tr = simulate.simulate(s, stream, hw, ms, dv, cfg)
                m = metrics_mod.compute(tr, s, hw, dv, cfg, stream)
                line_p.append(m.p99_e2e_ms)
                line_t.append(m.throughput_tps)
            print("    chunk : " + " ".join(f"{c:>7}" for c in FINE))
            print("    P99   : " + " ".join(f"{v:>7.0f}" for v in line_p))
            print("    thr   : " + " ".join(f"{v:>7.1f}" for v in line_t))
            best = FINE[min(range(len(FINE)), key=lambda i: line_p[i])]
            print(f"    => best={best}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
