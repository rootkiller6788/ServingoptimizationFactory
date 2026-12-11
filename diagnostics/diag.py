"""一次性诊断（跑完即弃）：把模拟时间分解到 prefill / decode / idle。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, metrics, model, simulate, workload  # noqa: E402
from serving.schema import Strategy

STRATEGIES = [
    Strategy(32, True, 512, 32, "fifo", 100000.0, 2048, 4, "small", "kv_aware"),
    Strategy(32, True, 512, 32, "fifo", 100000.0, 2048, 0, "none", "always"),
    Strategy(64, True, 256, 32, "fifo", 100000.0, 2048, 6, "small", "always"),
]


def main() -> int:
    cfg = config.load_config()
    hw = model.load_hardware(cfg["deployment"]["hardware"])
    ms = model.load_model(cfg["deployment"]["model"])
    dv = model.derive(ms)
    reqs = workload.generate(cfg)
    print(f"n={len(reqs)} span={reqs[-1].arrival_s:.1f}s "
          f"rate={cfg['workload']['arrival_rate']}")

    for s in STRATEGIES:
        tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
        m = metrics.compute(tr, s, hw, dv, cfg, reqs)

        by_kind: dict[str, list[float]] = {}
        for st in tr.steps:
            by_kind.setdefault(st.kind, []).append(st.us)
        total_s = tr.makespan_s
        print(f"\n{s.sid}")
        print(f"  makespan={total_s:.1f}s  thr={m.throughput_tps:.1f} tok/s "
              f"p50ttft={m.p50_ttft_ms:.0f}ms p99ttft={m.p99_ttft_ms:.0f}ms "
              f"p99e2e={m.p99_e2e_ms:.0f}ms")
        print(f"  done={m.n_done} batch={m.mean_batch:.2f} "
              f"kvblk={m.n_kv_blocked} busy={m.gpu_busy_frac:.3f}")
        for kind in ("idle", "prefill", "decode", "mixed"):
            us = by_kind.get(kind, [])
            if not us:
                continue
            tot = sum(us) / 1e6
            print(f"    {kind:8s} n={len(us):6d} total={tot:8.1f}s "
                  f"({tot / max(1e-9, total_s) * 100:5.1f}%) "
                  f"mean={tot / len(us) * 1000:8.2f}ms")

        # 延迟分解：随机取几条完成的请求
        outs = [o for o in tr.outcomes if not o.rejected and o.finish_s]
        outs.sort(key=lambda o: o.rid)
        print("    样本延迟(rid, ttft_ms, e2e_ms, out_tokens):")
        for o in outs[::max(1, len(outs) // 6)][:6]:
            print(f"      {o.rid} ttft={o.ttft_s * 1000:7.0f} "
                  f"e2e={(o.finish_s - o._arrival) * 1000:8.0f} "
                  f"out={o.output_tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
