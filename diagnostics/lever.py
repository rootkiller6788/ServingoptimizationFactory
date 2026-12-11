"""一次性脚本（跑完即弃）：测「batch_size 这个杠杆的响应曲线」。

为什么必须先测：我照着 roofline 推理出「访存受限 ⇒ 批越大每 token 越便宜」，
据此写了控制器，结果实测 P99 反而变差 21%。推理和实测对不上时，
**先量曲线**，再改规则 —— 否则只是在猜。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, metrics, model, simulate, strategy, workload  # noqa: E402
from serving.schema import Strategy  # noqa: E402


def run(s: Strategy, reqs, hw, ms, dv, cfg, label: str) -> None:
    tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
    m = metrics.compute(tr, s, hw, dv, cfg, reqs)
    cap = model.kv_capacity_tokens(hw, dv, s.kv_budget_mb, s.draft_model)
    print(f"  {label:<28} thr={m.throughput_tps:7.1f} p99={m.p99_e2e_ms:9.0f} "
          f"kvpk={tr.kv_peak_tokens:>7}/{cap} "
          f"vram={m.vram_peak_mb:6.0f} done={m.n_done} rej={m.n_rejected} "
          f"blk={tr.n_admission_blocked:>5} stall={tr.n_decode_stalled:>4} "
          f"busy={m.gpu_busy_frac:.3f} batch={m.mean_batch:.2f}")


def main() -> int:
    cfg = config.load_config(overrides={"workload": {"n_requests": 300}})
    hw = model.load_hardware(cfg["deployment"]["hardware"],
                             cfg["paths"]["hardware_dir"])
    ms = model.load_model(cfg["deployment"]["model"],
                          cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    base_reqs = workload.generate(cfg)
    cap256 = model.kv_capacity_tokens(hw, dv, 256, "tiny")
    cap1536 = model.kv_capacity_tokens(hw, dv, 1536, "small")
    print(f"kv_capacity: 256MB/tiny = {cap256} tokens ; "
          f"1536MB/small = {cap1536} tokens")
    print(f"prompt p50={workload.summarize(cfg, base_reqs)['prompt_len']['p50']:.0f} "
          f"output p50={workload.summarize(cfg, base_reqs)['output_len']['p50']:.0f}")

    scenarios = {
        "steady": base_reqs,
        "burst_3x": workload.burstify(base_reqs, 3.0),
        "overload_2x": workload.regime_shift(base_reqs, 2.0, 0.5),
        "overload_3x": workload.regime_shift(base_reqs, 3.0, 0.5),
    }

    # 基准：推荐的 16/8/256/tiny，以及激进的 64/16/1536/small
    rec = Strategy(batch_size=16, continuous=True, prefill_chunk=256,
                   decode_batch=8, priority="class", max_wait_ms=100000.0,
                   kv_budget_mb=256, spec_depth=2, draft_model="tiny",
                   admission="always")
    agg = Strategy(batch_size=64, continuous=True, prefill_chunk=256,
                   decode_batch=16, priority="srpt", max_wait_ms=2000.0,
                   kv_budget_mb=1536, spec_depth=4, draft_model="small",
                   admission="always")

    for tag, proto in (("REC 16/8/256/tiny", rec), ("AGG 64/16/1536/small", agg)):
        print(f"\n=== {tag} —— 只扫 batch_size ===")
        for name, reqs in scenarios.items():
            print(f" [{name}]")
            for b in (4, 8, 16, 32, 64):
                s = replace(proto, batch_size=b)
                run(s, reqs, hw, ms, dv, cfg, f"batch={b}")

    print("\n=== 只扫 decode_batch（batch 固定 64）===")
    for name, reqs in scenarios.items():
        print(f" [{name}]")
        for d in (4, 8, 16, 32):
            s = replace(rec, batch_size=64, decode_batch=d)
            run(s, reqs, hw, ms, dv, cfg, f"decode={d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
