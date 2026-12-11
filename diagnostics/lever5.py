"""一次性脚本（跑完即弃）：对**产物里实际的三个基准**扫 prefill_chunk。

为什么必须用实际的基准而不是我之前那个手写策略：`prefill_chunk` 的最优
与 `batch_size` / `decode_batch` / `kv_budget_mb` / `draft_model` 都耦合
（它们共同决定并发数与混批成本）。拿别的策略扫出来的最优，
不能用来判断「控制器停在某个档位对不对」。
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, metrics, model, simulate, workload  # noqa: E402
from serving.adaptive import chunk_ladder  # noqa: E402
from serving.schema import Strategy  # noqa: E402


def main() -> int:
    cfg = config.load_config()
    hw = model.load_hardware(cfg["deployment"]["hardware"],
                             cfg["paths"]["hardware_dir"])
    ms = model.load_model(cfg["deployment"]["model"],
                          cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    base_reqs = workload.generate(cfg)
    scenarios = {
        "steady": base_reqs,
        "burst_3x": workload.burstify(base_reqs, 3.0),
        "overload_2x": workload.regime_shift(base_reqs, 2.0, 0.5),
        "overload_3x": workload.regime_shift(base_reqs, 3.0, 0.5),
    }

    ad = json.loads((ROOT / "out" / "adaptive.json").read_text(encoding="utf-8"))
    for b in ad["bases"]:
        sid = b["sid"]
        doc = json.loads((ROOT / "out" / "strategy.json").read_text(
            encoding="utf-8"))
        # 从 sid 反推不出完整策略，所以从 trials.json 里找
        trials = json.loads((ROOT / "out" / "trials.json").read_text(
            encoding="utf-8"))
        found = None
        for t in trials["trials"]:
            if t["strategy"]["sid"] == sid:
                found = t["strategy"]
                break
        if found is None:
            print(f"[{b['label']}] {sid} 不在 trials 里（可能是构造的）")
            continue
        proto = Strategy.from_dict(found)
        ladder = chunk_ladder(int(proto.prefill_chunk))
        print(f"\n=== {b['label']}  {sid}")
        print(f"    ladder={ladder} base_chunk={proto.prefill_chunk}")
        for name, reqs in scenarios.items():
            cells = []
            for c in ladder:
                s = replace(proto, prefill_chunk=c)
                tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
                m = metrics.compute(tr, s, hw, dv, cfg, reqs)
                cells.append((c, m.throughput_tps, m.p99_e2e_ms))
            best = min(cells, key=lambda x: x[2])
            txt = "  ".join(f"{c}:{thr:.0f}/{p99:.0f}" for c, thr, p99 in cells)
            print(f"    {name:<13} {txt}   best={best[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
