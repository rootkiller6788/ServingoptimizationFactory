"""一次性探测（跑完即弃）：手选策略 + 小规模搜索，确认可行点存在。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, constraints, metrics, model, search,  # noqa: E402
                     simulate, strategy, workload)
from serving.schema import Strategy

HAND_PICKED = [
    # 设计上「应该好」的几条：大 KV、不超时、大 batch、投机
    Strategy(32, True, 512, 32, "fifo", 100000.0, 2048, 4, "small", "kv_aware"),
    Strategy(32, True, 512, 32, "fifo", 100000.0, 2048, 0, "none", "always"),
    Strategy(16, True, 256, 16, "sjf", 100000.0, 2048, 4, "small", "always"),
    Strategy(32, True, 1024, 32, "fifo", 2000.0, 1024, 2, "tiny", "always"),
    Strategy(8, True, 256, 8, "fifo", 500.0, 512, 0, "none", "always"),
    Strategy(64, True, 512, 32, "class", 100000.0, 2048, 6, "small", "wait_aware"),
]


def main() -> int:
    cfg = config.load_config()
    hw = model.load_hardware(cfg["deployment"]["hardware"])
    ms = model.load_model(cfg["deployment"]["model"])
    dv = model.derive(ms)
    reqs = workload.generate(cfg)
    print(f"n={len(reqs)} span={reqs[-1].arrival_s:.1f}s "
          f"slo p99<{cfg['slo']['p99_e2e_ms_max']}ms "
          f"vram<{cfg['slo']['vram_mb_max']}MB")

    print("\n--- 手选策略 ---")
    for s in HAND_PICKED:
        bad = strategy.structure_violations(s)
        if bad:
            print(f"{s.sid}\n  SKIP 结构非法: {bad}")
            continue
        tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
        m = metrics.compute(tr, s, hw, dv, cfg, reqs)
        ok, viol = constraints.evaluate(m, cfg)
        print(f"{s.sid}")
        print(f"   thr={m.throughput_tps:8.1f} p99={m.p99_e2e_ms:7.0f}ms "
              f"vram={m.vram_peak_mb:6.0f}MB done={m.n_done:4d} "
              f"rej={m.n_rejected:4d} kvblk={m.n_kv_blocked:5d} "
              f"batch={m.mean_batch:5.2f} busy={m.gpu_busy_frac:.3f} "
              f"feasible={ok} {viol}")

    print("\n--- 小规模搜索（budget=40）---")
    small = dict(cfg)
    small["search"] = dict(cfg["search"])
    small["search"]["budget"] = 40
    small["search"]["init_points"] = 10

    def evaluate_fn(s):
        tr = simulate.simulate(s, reqs, hw, ms, dv, small)
        m = metrics.compute(tr, s, hw, dv, small, reqs)
        return constraints.make_trial(s.sid, s, m, small, "probe")

    for searcher in search.build(small["search"]["searchers"]):
        t0 = time.time()
        res = search.run_search(searcher, small, evaluate_fn)
        feas = [t for t in res.trials if t.feasible]
        best = max(feas, key=lambda t: t.metrics.throughput_tps) if feas else None
        print(f"{res.searcher:10s} {time.time() - t0:5.1f}s "
              f"eval={res.n_evaluated} dup={res.n_duplicates} "
              f"feasible={len(feas)}")
        if best:
            print(f"    best thr={best.metrics.throughput_tps:.1f} "
                  f"p99={best.metrics.p99_e2e_ms:.0f}ms "
                  f"vram={best.metrics.vram_peak_mb:.0f}MB")
            print(f"    {best.strategy.sid}")
        else:
            print("    (无可行点)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
