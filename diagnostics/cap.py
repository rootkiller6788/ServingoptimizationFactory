"""一次性诊断（跑完即弃）：测「容量」和「容量随策略的散布」。

容量定义：全部请求 t=0 到达（arrival_rate 极高），makespan 内的 token 产出率。
这是**与到达率无关**的策略能力读数 —— 用它才能判断当前工作点
落在「所有策略都饿着」还是「所有策略都堵着」。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import config, constraints, metrics, model, simulate, workload  # noqa: E402
from serving.schema import Strategy  # noqa: E402

PROBE = [
    Strategy(4, False, 0, 4, "fifo", 100000.0, 2048, 0, "none", "always"),
    Strategy(8, True, 0, 8, "fifo", 100000.0, 2048, 0, "none", "always"),
    Strategy(16, True, 0, 16, "fifo", 100000.0, 2048, 0, "none", "always"),
    Strategy(32, True, 0, 32, "fifo", 100000.0, 2048, 0, "none", "always"),
    Strategy(64, True, 0, 64, "fifo", 100000.0, 2048, 0, "none", "always"),
    Strategy(16, True, 256, 16, "fifo", 100000.0, 1024, 0, "none", "always"),
    Strategy(16, True, 512, 16, "fifo", 100000.0, 512, 0, "none", "always"),
    Strategy(16, True, 512, 16, "fifo", 100000.0, 2048, 4, "small", "always"),
    Strategy(16, True, 512, 16, "fifo", 100000.0, 2048, 4, "tiny", "always"),
    Strategy(16, True, 512, 16, "fifo", 100000.0, 2048, 6, "small", "always"),
]


def main() -> int:
    base = config.load_config()
    hw = model.load_hardware(base["deployment"]["hardware"])
    ms = model.load_model(base["deployment"]["model"])
    dv = model.derive(ms)

    print(f"static_vram = {model.static_vram_mb(hw, dv):.0f} MB")
    for b in (256, 512, 1024, 2048):
        cap = model.kv_capacity_tokens(hw, dv, b)
        print(f"  kv_budget {b:5d} MB -> capacity {cap:6d} tokens")
    print(f"kv_bytes_per_token = {dv.kv_bytes_per_token:.0f} B")

    # 容量探测：全部 t=0 到达
    print("\n=== 容量探测（arrival_rate=1e6，请求几乎同时到达）")
    cfg0 = config.load_config(overrides={"workload": {"arrival_rate": 1e6}})
    reqs0 = workload.generate(cfg0)
    sm = workload.summarize(cfg0, reqs0)
    print(f"workload: prompt mean {sm['prompt_len']['mean']:.0f} p95 "
          f"{sm['prompt_len']['p95']:.0f} max {sm['prompt_len']['max']:.0f} | "
          f"output mean {sm['output_len']['mean']:.0f} max "
          f"{sm['output_len']['max']:.0f} | total {sm['total_tokens']} tok")
    print(f"{'strategy':<52} {'make':>7} {'thr':>8} {'rps':>6} {'p99e2e':>8} "
          f"{'vram':>6} {'batch':>6} {'busy':>5}")
    for s in PROBE:
        tr = simulate.simulate(s, reqs0, hw, ms, dv, cfg0)
        m = metrics.compute(tr, s, hw, dv, cfg0, reqs0)
        print(f"{s.sid:<52} {tr.makespan_s:7.1f} {m.throughput_tps:8.1f} "
              f"{m.throughput_rps:6.2f} {m.p99_e2e_ms:8.0f} "
              f"{m.vram_peak_mb:6.0f} {m.mean_batch:6.2f} {m.gpu_busy_frac:5.2f}")

    # 负载扫描
    print("\n=== 负载扫描")
    print(f"{'strategy':<44} {'rate':>5} {'done':>5} {'thr':>7} {'p99e2e':>7} "
          f"{'vram':>6} {'batch':>6} {'busy':>5} {'feas':>6}")
    for s in PROBE[:5] + PROBE[7:8]:
        for rate in (1.0, 1.5, 2.0, 3.0):
            cfg = config.load_config(overrides={"workload": {"arrival_rate": rate}})
            reqs = workload.generate(cfg)
            tr = simulate.simulate(s, reqs, hw, ms, dv, cfg)
            m = metrics.compute(tr, s, hw, dv, cfg, reqs)
            ok, viol = constraints.evaluate(m, cfg)
            print(f"{s.sid:<44} {rate:5.1f} {m.n_done:5d} {m.throughput_tps:7.1f} "
                  f"{m.p99_e2e_ms:7.0f} {m.vram_peak_mb:6.0f} "
                  f"{m.mean_batch:6.2f} {m.gpu_busy_frac:5.2f} "
                  f"{'Y' if ok else 'n':>6} {'' if ok else viol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
