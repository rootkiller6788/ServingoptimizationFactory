"""一次性冒烟脚本（跑完即弃）：检查基础层能不能跑通。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, constraints, metrics, model, simulate, strategy, workload  # noqa: E402


def main() -> int:
    cfg = config.load_config()
    print("defaults match :", config.assert_defaults_match_file() or "OK")
    print("validate       :", config.validate(cfg) or "OK")
    print("cross          :", config.cross_constraints(cfg) or "OK")

    hw = model.load_hardware(cfg["deployment"]["hardware"])
    ms = model.load_model(cfg["deployment"]["model"])
    dv = model.derive(ms)
    print(f"hw={hw.name} vram={hw.vram_mb}MB bw={hw.mem_bandwidth_gbps}GB/s")
    print(f"model={ms.name} params={dv.params / 1e9:.3f}B "
          f"weights={dv.weight_bytes / 1e9:.2f}GB")
    print(f"kv/token={dv.kv_bytes_per_token / 1024:.1f}KB "
          f"params_rel_err={dv.params_rel_err:.4f}")
    for budget in (256, 512, 1024, 2048, 4096):
        cap = model.kv_capacity_tokens(hw, dv, budget)
        print(f"  kv_cap@{budget}MB = {cap} tokens "
              f"({cap / (dv.kv_bytes_per_token / 1e6):.0f} MB)")

    t0 = time.time()
    reqs = workload.generate(cfg)
    gen_s = time.time() - t0
    s = workload.summarize(cfg, reqs)
    print(f"workload: n={len(reqs)} gen={gen_s:.2f}s fp={s['fingerprint']}")
    print(f"  span={s['span_s']:.1f}s offered={s['offered_load_rps']:.2f} rps "
          f"total_tokens={s['total_tokens']}")
    print(f"  prompt p50={s['prompt_len']['p50']:.0f} "
          f"p95={s['prompt_len']['p95']:.0f} max={s['prompt_len']['max']}")
    print(f"  output p50={s['output_len']['p50']:.0f} "
          f"p95={s['output_len']['p95']:.0f} max={s['output_len']['max']}")

    t0 = time.time()
    st = strategy.space_stats()
    print(f"space: raw={st['raw_space']} valid={st['valid_space']} "
          f"pruned={st['pruned']} ({st['prune_frac'] * 100:.1f}%) "
          f"[{time.time() - t0:.2f}s]")
    print(f"  by rule: {st['pruned_by_rule']}")

    # 取几条有代表性的策略各跑一次
    samples = []
    seen: set[str] = set()
    for s_ in strategy.iter_valid():
        key = (s_.continuous, s_.spec_depth > 0, s_.batch_size >= 32)
        if key not in seen:
            seen.add(key)
            samples.append(s_)
        if len(samples) >= 6:
            break

    print("\n--- 单次模拟 ---")
    for s_ in samples:
        t0 = time.time()
        tr = simulate.simulate(s_, reqs, hw, ms, dv, cfg)
        m = metrics.compute(tr, s_, hw, dv, cfg, reqs)
        ok, bad = constraints.evaluate(m, cfg)
        print(f"{s_.sid}")
        print(f"  {time.time() - t0:5.2f}s steps={len(tr.steps):6d} "
              f"thr={m.throughput_tps:8.1f} tok/s p99e2e={m.p99_e2e_ms:8.0f}ms "
              f"vram={m.vram_peak_mb:6.0f}MB")
        print(f"        done={m.n_done} rej={m.n_rejected} busy={m.gpu_busy_frac:.3f} "
              f"batch={m.mean_batch:.2f} kvblk={m.n_kv_blocked} stall={m.n_decode_stalled} "
              f"feasible={ok} {bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
