"""一次性脚本（跑完即弃）：测 `prefill_chunk` 这个杠杆。

`batch_size` / `decode_batch` 已实测无效（KV 池才是瓶颈）。
`prefill_chunk` 是剩下的唯一候选：它的语义是「一步 prefill 的 token 预算」，
直接决定**混批步的算力开销** —— 也就是新请求进场会不会拖死正在 decode 的请求。
如果连它也无效，那么「本模型里运行时没有可用杠杆」就是一个结论，
而不是一个借口。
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
        "overload_2x": workload.regime_shift(base_reqs, 2.0, 0.5),
        "overload_3x": workload.regime_shift(base_reqs, 3.0, 0.5),
    }

    rec = strategy.Strategy(
        batch_size=16, continuous=True, prefill_chunk=256, decode_batch=8,
        priority="class", max_wait_ms=100000.0, kv_budget_mb=256,
        spec_depth=2, draft_model="tiny", admission="always")
    agg = strategy.Strategy(
        batch_size=64, continuous=True, prefill_chunk=256, decode_batch=16,
        priority="srpt", max_wait_ms=2000.0, kv_budget_mb=1536,
        spec_depth=4, draft_model="small", admission="always")

    for tag, proto in (("REC 16/8/256/tiny", rec), ("AGG 64/16/1536/small", agg)):
        print(f"\n=== {tag} —— 只扫 prefill_chunk ===")
        for name, reqs in scenarios.items():
            print(f" [{name}]")
            for c in (0, 128, 256, 512, 1024, 2048):
                s = replace(proto, prefill_chunk=c)
                tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
                m = metrics.compute(tr, s, hw, dv, cfg, reqs)
                print(f"   chunk={c:<5} thr={m.throughput_tps:7.1f} "
                      f"p99={m.p99_e2e_ms:9.0f} "
                      f"busy={m.gpu_busy_frac:.3f} "
                      f"mixed={sum(1 for x in tr.steps if x.kind=='mixed'):>5} "
                      f"pf={sum(1 for x in tr.steps if x.kind=='prefill'):>5} "
                      f"dc={sum(1 for x in tr.steps if x.kind=='decode'):>5} "
                      f"done={m.n_done} rej={m.n_rejected}")

    print("\n=== 只扫 priority（batch 64 / KV 1536）===")
    for name, reqs in scenarios.items():
        print(f" [{name}]")
        for p in ("fifo", "sjf", "srpt", "class"):
            s = replace(agg, priority=p)
            tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
            m = metrics.compute(tr, s, hw, dv, cfg, reqs)
            print(f"   prio={p:<6} thr={m.throughput_tps:7.1f} "
                  f"p99={m.p99_e2e_ms:9.0f} done={m.n_done} "
                  f"rej={m.n_rejected} busy={m.gpu_busy_frac:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
