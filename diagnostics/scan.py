"""一次性扫描（跑完即弃）：找负载-吞吐的拐点。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, constraints, metrics, model, simulate, workload  # noqa: E402
from serving.schema import Strategy

GOOD = [
    Strategy(32, True, 512, 32, "fifo", 100000.0, 2048, 4, "small", "kv_aware"),
    Strategy(16, True, 256, 8, "fifo", 100.0, 1024, 2, "tiny", "wait_aware"),
    Strategy(64, True, 256, 32, "fifo", 100000.0, 2048, 6, "small", "always"),
]


def main() -> int:
    base = config.load_config()
    hw = model.load_hardware(base["deployment"]["hardware"])
    ms = model.load_model(base["deployment"]["model"])
    dv = model.derive(ms)

    rates = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
    for s in GOOD:
        print(f"\n=== {s.sid}")
        print(f"{'rate':>6} {'done':>5} {'thr':>8} {'p99e2e':>9} {'p99ttft':>9} "
              f"{'p99tpot':>9} {'vram':>6} {'batch':>6} {'busy':>5} {'feas':>5}")
        for rate in rates:
            cfg = config.load_config(overrides={
                "workload": {"arrival_rate": rate}})
            reqs = workload.generate(cfg)
            tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
            m = metrics.compute(tr, s, hw, dv, cfg, reqs)
            ok, viol = constraints.evaluate(m, cfg)
            print(f"{rate:6.1f} {m.n_done:5d} {m.throughput_tps:8.1f} "
                  f"{m.p99_e2e_ms:9.0f} {m.p99_ttft_ms:9.0f} "
                  f"{m.p99_tpot_ms:9.1f} {m.vram_peak_mb:6.0f} "
                  f"{m.mean_batch:6.2f} {m.gpu_busy_frac:5.2f} "
                  f"{'Y' if ok else 'n':>5} {'' if ok else viol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
