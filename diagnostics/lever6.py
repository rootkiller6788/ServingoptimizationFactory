"""`prefill_chunk` 档位表：**单条请求流**、四个场景。

⚠️ **它不是权威表。** 权威表是 `lever8.py`（跨 8 条请求流，单一口径），
`src/serving/adaptive.py` 与 `schema.py` 的文档引用的都是那一张。

这个脚本的价值在于**换一个口径看同一件事**：
- 它扫四个场景（`steady` / `burst_3x` / `overload_2x` / `overload_3x`），
  而 `lever8` 只看 `overload_3x`；
- 它的档位表里有 `0 / 256 / 512` 这些「两端」，用来确认**内部最优**存在。

⚠️ **但它有一个已知的坑，值得原样留着当反面教材**：
它的网格是 `(0, 64, 96, 128, 256, 512)` —— **没有 80**。
于是它把 `64` 报成最优，只因为候选里没有 80。
「表里谁最好」在**缺少候选**时是一个没有意义的读数。

口径：基准 = 搜索给出的**推荐策略**（`out/strategy.json`，即产物本身）；
场景 = `pipeline.ADAPTIVE_SCENARIOS` 里那四个；每格一行读数。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, metrics as metrics_mod, model,  # noqa: E402
                     pipeline, schema, simulate, strategy as strat, workload)

CHUNKS = (0, 64, 96, 128, 256, 512)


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
    base = strat.Strategy(**{k: v for k, v in rec.items()
                             if k in schema.AXIS_ORDER})
    print(f"base = {base.sid}\n")

    for sc in pipeline.ADAPTIVE_SCENARIOS:
        stream = pipeline._scenario_stream(reqs, sc)
        print(f"--- {sc.name}  kind={sc.kind} factor={sc.factor} "
              f"switch_frac={sc.switch_frac} ---")
        print(f"{'chunk':>6} {'thr_tps':>9} {'p99_e2e':>9} {'p99_ttft':>9} "
              f"{'p99_tpot':>9} {'gpu_busy':>9} {'rej':>5}")
        best_c, best_p = None, float("inf")
        for c in CHUNKS:
            s = strat.Strategy(**{**{k: getattr(base, k)
                                     for k in schema.AXIS_ORDER},
                                  "prefill_chunk": c})
            tr = simulate.simulate(s, stream, hw, ms, dv, cfg)
            m = metrics_mod.compute(tr, s, hw, dv, cfg, stream)
            print(f"{c:>6} {m.throughput_tps:>9.1f} {m.p99_e2e_ms:>9.0f} "
                  f"{m.p99_ttft_ms:>9.0f} {m.p99_tpot_ms:>9.1f} "
                  f"{m.gpu_busy_frac:>9.2f} {m.n_rejected:>5}")
            if m.p99_e2e_ms < best_p:
                best_c, best_p = c, m.p99_e2e_ms
        print(f"  => 最低 P99 的档位: chunk={best_c} ({best_p:.0f} ms)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
