"""**唯一一张** `prefill_chunk` 档位表（跨 8 条请求流）。

`src/serving/adaptive.py` 模块文档里那张表就是本脚本的输出 ——
两处必须一致，所以表只在这里算，文档只引用。

## 口径（**必须写死，否则又是一张拼凑的表**）

- 基准：`out/strategy.json` 里的**推荐策略**（即产物本身）
- 场景：`pipeline.ADAPTIVE_SCENARIOS` 里的 `overload_3x`
- 请求流：顶层 seed `20261003` 与 `1..7`，共 8 条
  （`workload_seed` 的成分含 `cfg["seed"]`，所以换 seed 就是换流）
- 档位：`0, 64, 80, 96, 112, 128, 144, 160, 256, 512`

## 它回答什么

`lever7` 测到 chunk 曲线是**锯齿**的（96 处有陡降）。锯齿有两种来源：

  (a) **真实最优**：换一条请求流最优位置仍在同一带 ⇒ 可以把那档写进网格。
  (b) **单流伪影**：chunk 与「这一条流」的到达/长度节奏对上拍子，
      换条流 argmin 就乱跳 ⇒ **不能**把任何单点比较的结果写进网格 ——
      那等于把一个伪影固化成设计。

## 结论（实测）

argmin 在 8 条流上是 `{80: 4, 96: 2, 64: 1, 112: 1}` —— **乱跳**。
所以 (b)：**「最优 chunk」不是一个稳定对象**，网格补点只能承诺
**方向**（80~96 这一带），不能承诺**单点**。

三条读数：
1. **有内部最优**：`0` 那一档中位吞吐 222.9（对比 80 的 257.6），
   两端都差 —— 太小则一步 prefill 全进、混批步把 decode 拖死。
2. **128 不是那个最优**：`80 胜 128` 是 **8/8**、`96 胜 128` 是 **8/8**。
   而 128 正是上一轮「实测加上去」的那一档（见 `schema.AXIS_DOMAIN`）——
   加点的方向对，位置错了。
3. **argmin 不稳**（见上）。

⚠️ 第三条推翻了前两条想说的话：既然最优位置在流之间漂移，
「在一条流上比两个相邻档位」的信噪比就是不够的 ——
这正是控制器必须能**弃权**的原因。
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serving import (config, metrics as metrics_mod, model,  # noqa: E402
                     pipeline, schema, simulate, strategy as strat, workload)

CHUNKS = (0, 64, 80, 96, 112, 128, 144, 160, 256, 512)
SEEDS = (20261003, 1, 2, 3, 4, 5, 6, 7)

#: 文档里点名要比的几对（左胜右的流数）。
PAIRS = ((80, 128), (96, 128), (80, 64), (80, 96), (128, 256))


def main() -> int:
    cfg0 = config.load_config()
    hw = model.load_hardware(cfg0["deployment"]["hardware"],
                             cfg0["paths"]["hardware_dir"])
    ms = model.load_model(cfg0["deployment"]["model"],
                          cfg0["paths"]["models_dir"])
    dv = model.derive(ms)

    rec = json.load(open(ROOT / "out" / "strategy.json",
                         encoding="utf-8"))["strategy"]
    base0 = strat.Strategy(**{k: v for k, v in rec.items()
                              if k in schema.AXIS_ORDER})

    sc = [s for s in pipeline.ADAPTIVE_SCENARIOS
          if s.name == "overload_3x"][0]

    print(f"base = {base0.sid}")
    print(f"scenario = {sc.name}")
    print(f"streams = {len(SEEDS)} 条（顶层 seed {SEEDS[0]} 与 {SEEDS[1]}.."
          f"{SEEDS[-1]}）\n")

    p99: dict[int, list[float]] = {c: [] for c in CHUNKS}
    thr: dict[int, list[float]] = {c: [] for c in CHUNKS}
    for seed in SEEDS:
        cfg = config.load_config(overrides={"seed": seed})
        reqs = workload.generate(cfg)
        stream = pipeline._scenario_stream(reqs, sc)
        for c in CHUNKS:
            s = strat.Strategy(**{**{k: getattr(base0, k)
                                     for k in schema.AXIS_ORDER},
                                  "prefill_chunk": c})
            tr = simulate.simulate(s, stream, hw, ms, dv, cfg)
            m = metrics_mod.compute(tr, s, hw, dv, cfg, stream)
            p99[c].append(m.p99_e2e_ms)
            thr[c].append(m.throughput_tps)

    print(f"{'chunk':>5} | 8 条请求流上的 P99（ms）"
          f"{'':<16} | 中位 P99 | 中位吞吐")
    for c in CHUNKS:
        cells = " ".join(f"{v:6.0f}" for v in p99[c])
        print(f"{c:>5} | {cells} | {statistics.median(p99[c]):8.0f} | "
              f"{statistics.median(thr[c]):8.1f}")

    print()
    for a, b in PAIRS:
        n = sum(1 for x, y in zip(p99[a], p99[b]) if x < y)
        print(f"  {a:>4} 胜 {b:>4}: {n}/{len(SEEDS)}")

    am = [min(CHUNKS, key=lambda c: p99[c][i]) for i in range(len(SEEDS))]
    tally = dict(sorted(Counter(am).items()))
    print(f"\nargmin 分布: {tally}")
    print("⇒ 乱跳 ⇒ 网格补点只能承诺**方向**，不能承诺单点。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
