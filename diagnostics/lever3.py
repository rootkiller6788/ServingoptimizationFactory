"""一次性脚本（跑完即弃）：细扫 `prefill_chunk`，定位最优区间。

粗扫显示 128 明显优于 256，而 `AXIS_DOMAIN` 里**没有 128**
（只有 0/256/512/1024）—— 也就是说搜索器无论怎么搜都够不到这个点。
这属于「空间离散化漏掉了好区域」，要先用细扫确认它是真的峰，
而不是粗扫的偶然，再决定要不要动 `AXIS_DOMAIN`。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, metrics, model, simulate, strategy, workload  # noqa: E402


def main() -> int:
    cfg = config.load_config(overrides={"workload": {"n_requests": 300}})
    hw = model.load_hardware(cfg["deployment"]["hardware"],
                             cfg["paths"]["hardware_dir"])
    ms = model.load_model(cfg["deployment"]["model"],
                          cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    base_reqs = workload.generate(cfg)
    scenarios = {
        "steady": base_reqs,
        "burst_3x": workload.burstify(base_reqs, 3.0),
        "overload_3x": workload.regime_shift(base_reqs, 3.0, 0.5),
    }
    agg = strategy.Strategy(
        batch_size=64, continuous=True, prefill_chunk=256, decode_batch=16,
        priority="srpt", max_wait_ms=2000.0, kv_budget_mb=1536,
        spec_depth=4, draft_model="small", admission="always")

    chunks = (32, 48, 64, 96, 128, 160, 192, 256, 384, 512)
    print(f"{'chunk':>6} " + " ".join(f"{n:>22}" for n in scenarios))
    print(f"{'':>6} " + " ".join(f"{'thr':>9}{'p99':>13}" for _ in scenarios))
    best: dict[str, tuple[int, float, float]] = {}
    for c in chunks:
        s = replace(agg, prefill_chunk=c)
        cells = []
        for name, reqs in scenarios.items():
            tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
            m = metrics.compute(tr, s, hw, dv, cfg, reqs)
            cells.append(f"{m.throughput_tps:9.1f}{m.p99_e2e_ms:13.0f}")
            prev = best.get(name)
            # 用「P99 最低」当判据（吞吐在各 chunk 间几乎不变）
            if prev is None or m.p99_e2e_ms < prev[2]:
                best[name] = (c, m.throughput_tps, m.p99_e2e_ms)
        print(f"{c:>6} " + " ".join(cells))
    print("\n按 P99 最优的 chunk：")
    for name, (c, thr, p99) in best.items():
        print(f"  {name:<14} chunk={c:<5} thr={thr:.1f} p99={p99:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
