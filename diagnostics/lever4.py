"""一次性脚本（跑完即弃）：不同**负载水平**下 `prefill_chunk` 的最优档位。

前一轮的结论是「网格上 128 在稳态/突发/超载里都最优」⇒ 控制器无事可做。
但那些场景**负载都很重**（系统接近饱和）。闭环真正该被检验的地方是
**负载跨越轻/重两侧**：轻载时没有 decode 争用，大 chunk 应该更好；
重载时争用激烈，小 chunk 应该更好。如果连轻载下最优也是 128，
那么「本模型里闭环没有可用空间」就是一个**结论**，不是我没测到。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, metrics, model, simulate, strategy, workload  # noqa: E402


def main() -> int:
    base_cfg = config.load_config(overrides={"workload": {"n_requests": 300}})
    hw = model.load_hardware(base_cfg["deployment"]["hardware"],
                             base_cfg["paths"]["hardware_dir"])
    ms = model.load_model(base_cfg["deployment"]["model"],
                          base_cfg["paths"]["models_dir"])
    dv = model.derive(ms)

    agg = strategy.Strategy(
        batch_size=64, continuous=True, prefill_chunk=128, decode_batch=16,
        priority="srpt", max_wait_ms=2000.0, kv_budget_mb=1536,
        spec_depth=4, draft_model="small", admission="always")
    rec = strategy.Strategy(
        batch_size=16, continuous=True, prefill_chunk=128, decode_batch=8,
        priority="class", max_wait_ms=100000.0, kv_budget_mb=256,
        spec_depth=2, draft_model="tiny", admission="always")

    chunks = (0, 128, 256, 512, 1024)
    for rate in (0.75, 1.5, 3.0, 6.0):
        cfg = config.load_config(overrides={
            "workload": {"n_requests": 300, "arrival_rate": rate}})
        reqs = workload.generate(cfg)
        summ = workload.summarize(cfg, reqs)
        print(f"\n=== arrival_rate={rate}  "
              f"offered={summ['offered_load_rps']:.2f} rps "
              f"span={summ['span_s']:.0f}s ===")
        for tag, proto in (("REC", rec), ("AGG", agg)):
            row = []
            for c in chunks:
                s = replace(proto, prefill_chunk=c)
                tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
                m = metrics.compute(tr, s, hw, dv, cfg, reqs)
                row.append((c, m.throughput_tps, m.p99_e2e_ms,
                            m.gpu_busy_frac))
            best = min(row, key=lambda r: r[2])
            print(f"  {tag}: " + "  ".join(
                f"{c}→{thr:.0f}/{p99:.0f}" for c, thr, p99, _b in row))
            print(f"      best chunk={best[0]} "
                  f"(thr={best[1]:.1f} p99={best[2]:.0f} "
                  f"busy={best[3]:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
