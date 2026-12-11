"""一次性脚本（跑完即弃）：控制器为什么在 burst_3x 上采纳更差的档位。

上一轮的疑点：`aggressive` 基准在 `burst_3x` 上把 128 换成 256，
依据是探测块的窗口 p95 2115 -> 2054 ms（-2.9%），
但整轮 P99 2445 -> 3176（+29.9%）。独立扫描（lever5）也说 128 更好。

两个候选机制，必须分开：
  (M1) **块间负载不对称** —— 探测块与利用块落在 burst 的不同相位，
       比较里混进了负载差异，不是档位差异。
  (M2) **分位数口径不一致** —— 控制器比的是「24 步窗口的 p95」
       （窗口内完成数只有 5~8 条，p95 几乎是最大值），
       而判据看的是「整轮 p99」。改善 p95 却恶化 p99 是可能的。

判据：
  M1 成立 ⇒ 两块的 `done`（每窗完成数）有系统性差异。
  M2 成立 ⇒ 两块 done 相当，但窗口 p95 与整轮 p99 方向相反。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (adaptive, config, metrics as metrics_mod,  # noqa: E402
                     model, pareto, pipeline, simulate, workload)


class Spy(adaptive.AdaptiveController):
    """把每个块的两侧读数原样记下来。"""

    def __init__(self, base, cfg):
        super().__init__(base, cfg)
        self.blocks: list[dict] = []

    def _adjudicate(self, recent, p95):
        ca = self.obs.get(self._challenger)
        ia = self.obs.get(self.arm)
        if ca is not None and ia is not None and ca["n"] > 0 and ia["n"] > 0:
            self.blocks.append({
                "step": self.step_i,
                "inc": self.ladder[self.arm],
                "cha": self.ladder[self._challenger],
                "inc_mean": adaptive._mean(ia),
                "cha_mean": adaptive._mean(ca),
                "inc_n": ia["n"], "cha_n": ca["n"],
                "won": adaptive.AdaptiveController._better(
                    self, adaptive._mean(ca), adaptive._mean(ia)),
            })
        super()._adjudicate(recent, p95)


def main() -> int:
    cfg = config.load_config(overrides={
        "search": {"budget": 60, "init_points": 16},
        "workload": {"n_requests": 300},
    })
    hw = model.load_hardware(cfg["deployment"]["hardware"],
                             cfg["paths"]["hardware_dir"])
    ms = model.load_model(cfg["deployment"]["model"],
                          cfg["paths"]["models_dir"])
    dv = model.derive(ms)
    reqs = workload.generate(cfg)
    ev = pipeline._Evaluator(cfg, hw, ms, dv, reqs)

    searchers = pipeline.strat_search_build(cfg)
    res = [pipeline.searcher_run(s, cfg, ev) for s in searchers]
    merged = pipeline._merge_trials(res)
    feas = [t for t in merged if t.feasible]
    ref = pareto.reference_point([pipeline.objectives_of(t.metrics)
                                  for t in feas] or [(0.0, 0.0, 0.0)])
    pareto.annotate(merged, feasible_only=True)
    front = pareto.frontier_of(merged)
    rec = pipeline._recommended(front)
    bases = pipeline._adaptive_bases(feas, rec)
    print("bases:", [(lbl, s.sid) for lbl, s in bases])

    sc = [s for s in pipeline.ADAPTIVE_SCENARIOS if s.name == "burst_3x"][0]
    stream = pipeline._scenario_stream(reqs, sc)
    summary = workload.summarize(cfg, stream)

    for label, base in bases:
        if label != "aggressive":
            continue
        print(f"\n=== base={label} chunk={base.prefill_chunk} "
              f"scenario={sc.name} kind={sc.kind} factor={sc.factor} ===")
        for tag, ctrl in (("fixed", adaptive.FixedController(base)),
                          ("adaptive", Spy(base, cfg))):
            tr = simulate.simulate(base, stream, hw, ms, dv, cfg,
                                   controller=ctrl)
            m = metrics_mod.compute(tr, base, hw, dv, cfg, stream)
            print(f"  {tag:<9} p99={m.p99_e2e_ms:>8.0f}ms "
                  f"p99ttft={m.p99_ttft_ms:>8.0f}ms "
                  f"p99tpot={m.p99_tpot_ms:>7.1f}ms "
                  f"thr={m.throughput_tps:>7.1f} "
                  f"rej={m.n_rejected} ovf={m.n_overflow}")
            if isinstance(ctrl, Spy):
                print(f"  probes={ctrl.n_probes} abstain={ctrl.n_abstain} "
                      f"switches={len(ctrl.switches)} conv={ctrl.converged} "
                      f"final={ctrl.ladder[ctrl.arm]}")
                print(f"  {'step':>5} {'inc':>5} {'cha':>5} "
                      f"{'incD':>6} {'chaD':>6} {'incP95':>8} {'chaP95':>8} "
                      f"{'incN':>5} {'chaN':>5} won")
                for b in ctrl.blocks:
                    print(f"  {b['step']:>5} {b['inc']:>5} {b['cha']:>5} "
                          f"{b['inc_mean']['done']:>6.1f} "
                          f"{b['cha_mean']['done']:>6.1f} "
                          f"{b['inc_mean']['p95']:>8.0f} "
                          f"{b['cha_mean']['p95']:>8.0f} "
                          f"{b['inc_n']:>5.0f} {b['cha_n']:>5.0f} "
                          f"{'YES' if b['won'] else 'no'}")
                for s in ctrl.switches:
                    print(f"    MOVE step={s['step']} "
                          f"{s['from_chunk']}->{s['to_chunk']} {s['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
